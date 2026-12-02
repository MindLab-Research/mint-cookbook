from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ....core.http_clients import GaodeClient, LLMClient


class ProfileEnrichError(Exception):
    """Raised when profile enrichment cannot produce quality data (e.g. Gaode unavailable)."""


ALLOWED_DECISIONS = {"reject", "repair", "pass"}


WORK_KEYWORDS = {
    "医生": "医院",
    "护士": "医院",
    "教师": "学校",
    "学生": "大学",
    "工程师": "软件园",
    "算法工程师": "科技园",
    "产品经理": "写字楼",
    "销售": "购物中心",
    "司机": "客运站",
    "自由职业": "咖啡馆",
}


@dataclass
class Anchor:
    anchor_id: str
    name: str
    address: str
    longitude: float
    latitude: float
    district: str = ""


def enrich_profiles(
    profiles: list[dict[str, str]],
    gaode: GaodeClient,
    llm: LLMClient,
    rng: random.Random,
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for profile in profiles:
        enriched.append(enrich_profile(profile, gaode, llm, rng))
    return enriched


def make_enriched_profile(
    index: int,
    gaode: GaodeClient,
    llm: LLMClient,
    rng: random.Random,
    *,
    workspace_root: Path,
) -> dict[str, Any]:
    """Sample one weighted seed profile and enrich it via Gaode + LLM.

    Shared by the OTA and instore orchestrators (delivery samples a batch of
    seed profiles separately, then calls ``enrich_profiles``). Steps:
      1. ``make_user_profile(index + 1, ...)`` -> 8 seed fields (用户id/职业/性别/
         年龄段/常住地/饮食禁忌/家庭情况/性格) from the official weighted
         distribution, plus empty 家庭住址/工作地址.
      2. ``enrich_profile`` -> fills 家庭住址/工作地址 with real Gaode POIs, adds
         家庭坐标/工作坐标 + 地理画像 + 消费画像.

    The result carries the official 10 user_profile fields (Chinese keys) plus
    extra geo/spending sub-dicts that downstream history sampling, the LLM
    payload, and (instore) home-anchored shop search consume.

    Args:
        index: 0-based task index; ``index + 1`` seeds ``make_user_profile``.
        workspace_root: Directory holding ``user_profiles/user_profile_expand.json``
            (the shared field distribution). Each orchestrator passes its own
            ``WORKSPACE_ROOT`` so this helper does not assume a fixed depth.

    Raises:
        ProfileEnrichError: If Gaode is unavailable (hard-reject, no fallback).
    """
    from user_profiles.generate_user_profiles import build_probability_table, make_user_profile

    raw = json.loads(
        (workspace_root / "user_profiles" / "user_profile_expand.json").read_text(encoding="utf-8")
    )
    opts = raw["normalized_field_options"]
    probs = build_probability_table(opts)
    seed_profile = make_user_profile(index + 1, rng, opts, probs)
    return enrich_profile(seed_profile, gaode, llm, rng)


def enrich_profile(
    profile: dict[str, str],
    gaode: GaodeClient,
    llm: LLMClient,
    rng: random.Random,
) -> dict[str, Any]:
    city = _clean_city(profile.get("常住地") or "上海")
    home_candidates = _build_home_candidates(profile, city, gaode, rng)
    home_anchor = _select_anchor_with_llm(
        profile=profile,
        city=city,
        llm=llm,
        candidates=home_candidates,
        role="home",
    )
    work_keyword = _work_keyword(profile.get("职业", ""))
    work_candidates = _build_work_candidates_near_home(
        city=city,
        work_keyword=work_keyword,
        home_anchor=home_anchor,
        gaode=gaode,
        rng=rng,
    )
    work_anchor = _select_anchor_with_llm(
        profile=profile,
        city=city,
        llm=llm,
        candidates=work_candidates,
        role="work",
        selected_home=home_anchor,
    )

    enriched = dict(profile)
    enriched["常住地"] = city
    enriched["家庭住址"] = home_anchor.address
    enriched["工作地址"] = work_anchor.address
    enriched["家庭坐标"] = {
        "longitude": home_anchor.longitude,
        "latitude": home_anchor.latitude,
    }
    enriched["工作坐标"] = {
        "longitude": work_anchor.longitude,
        "latitude": work_anchor.latitude,
    }
    enriched["地理画像"] = {
        "家庭地标": home_anchor.name,
        "工作地标": work_anchor.name,
        "家庭行政区": home_anchor.district,
        "工作行政区": work_anchor.district,
        "工作日活动半径米": rng.choice([2500, 3000, 3500, 4000]),
        "休息日活动半径米": rng.choice([4000, 5000, 6000, 8000]),
    }
    enriched["消费画像"] = _spending_profile(profile, rng)
    return enriched


def _build_home_candidates(
    profile: dict[str, str],
    city: str,
    gaode: GaodeClient,
    rng: random.Random,
    max_candidates: int = 24,
) -> list[Anchor]:
    occupation = profile.get("职业", "")
    centers = _home_search_centers(city, occupation, gaode, rng)
    # Tight first (8km, one page); widen once to 30km only if the city center
    # has no nearby residential POIs, then fail hard.
    for radius in (8000, 30000):
        candidates = _collect_candidates_from_gaode(
            gaode=gaode,
            city=city,
            keywords="住宅小区",
            centers=centers,
            max_candidates=max_candidates,
            radius=radius,
        )
        if candidates:
            return candidates
    raise ProfileEnrichError(
        f"No home candidates found for city={city}. Gaode API may be disabled."
    )


def _build_work_candidates_near_home(
    city: str,
    work_keyword: str,
    home_anchor: Anchor,
    gaode: GaodeClient,
    rng: random.Random,
    max_candidates: int = 24,
) -> list[Anchor]:
    # Single center near home (eval stores sit ~2km from the anchor); offset a
    # little so work != home exactly.
    home_location = f"{home_anchor.longitude},{home_anchor.latitude}"
    centers = [_offset_location(home_location, rng, min_km=2.0, max_km=8.0)]
    # 职业专属关键词可能在某些位置半径内搜不到真实 POI；依次回退到更宽的
    # 工作地点关键词，全部仍是高德真 POI。先在 8km 内逐个关键词试，全空再把
    # 半径放宽到 30km 重试一轮，仍空才硬失败。
    keyword_fallbacks: list[str] = []
    for kw in [work_keyword, "写字楼", "公司", "产业园"]:
        if kw not in keyword_fallbacks:
            keyword_fallbacks.append(kw)
    for radius in (8000, 30000):
        for keyword in keyword_fallbacks:
            candidates = _collect_candidates_from_gaode(
                gaode=gaode,
                city=city,
                keywords=keyword,
                centers=centers,
                max_candidates=max_candidates,
                radius=radius,
            )
            if candidates:
                return candidates
    raise ProfileEnrichError(
        f"No work candidates found for city={city} keyword={work_keyword} "
        f"(tried fallbacks {keyword_fallbacks}). Gaode API may be disabled."
    )


def _select_anchor_with_llm(
    profile: dict[str, str],
    city: str,
    llm: LLMClient,
    candidates: list[Anchor],
    role: str,
    selected_home: Anchor | None = None,
) -> Anchor:
    semantic = llm.complete_json(
        system_prompt=(
            "你是用户地理画像合成器。请从候选地点中选择最合理的地点。"
            "只输出JSON，字段为 anchor_id,reason。"
            "选择必须符合用户职业、年龄段、家庭情况和常住地的现实合理性。"
        ),
        user_payload={
            "role": role,
            "city": city,
            "profile": {
                "职业": profile.get("职业"),
                "年龄段": profile.get("年龄段"),
                "家庭情况": profile.get("家庭情况"),
                "常住地": profile.get("常住地"),
            },
            "selected_home": _anchor_payload(selected_home) if selected_home else None,
            "candidates": [_anchor_payload(anchor) for anchor in candidates],
        },
    )
    anchor_id = semantic.get("anchor_id")
    if isinstance(anchor_id, str):
        for candidate in candidates:
            if candidate.anchor_id == anchor_id:
                return candidate
    raise ProfileEnrichError(
        f"LLM did not pick a valid {role} anchor_id "
        f"(returned {anchor_id!r}; valid={[c.anchor_id for c in candidates]})"
    )


def _collect_candidates_from_gaode(
    gaode: GaodeClient,
    city: str,
    keywords: str,
    centers: list[str],
    max_candidates: int,
    radius: int = 8000,
    max_records: int = 25,
) -> list[Anchor]:
    # World anchoring is mandatory: never silently degrade to LLM-fabricated
    # addresses. The orchestrator preflights gaode.enabled; this is a backstop.
    if not gaode.enabled:
        raise ProfileEnrichError(
            "Gaode API is disabled (no key configured); refusing to fabricate "
            "user anchors. Configure GAODE_* keys in .env."
        )
    # Search scale aligned to eval: 98% of delivery stores sit within 10km of the
    # task anchor (median 1.9km), so a single 8km page of 25 candidates is plenty
    # for picking a home/work anchor. Callers widen the radius only on a miss.
    try:
        merged_pois: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for location in centers:
            for poi in gaode.search_around_all(
                location=location,
                keywords=keywords,
                radius=radius,
                max_records=max_records,
                page_size=25,
                sortrule="distance",
            ):
                poi_id = str(poi.get("id") or "")
                if poi_id and poi_id in seen_ids:
                    continue
                if poi_id:
                    seen_ids.add(poi_id)
                merged_pois.append(poi)
        normalized = [gaode.normalize_poi(poi) for poi in merged_pois]
        anchors: list[Anchor] = []
        for poi in normalized:
            if not poi["name"] or not poi["address"] or poi["longitude"] is None or poi["latitude"] is None:
                continue
            anchor_id = str(poi["id"] or poi["name"])
            anchors.append(
                Anchor(
                    anchor_id=anchor_id,
                    name=poi["name"],
                    address=_full_address(city, poi["district"], poi["address"], poi["name"]),
                    longitude=float(poi["longitude"]),
                    latitude=float(poi["latitude"]),
                    district=poi["district"],
                )
            )
        return anchors[:max_candidates]
    except Exception:
        return []


def _home_search_centers(
    city: str,
    occupation: str,
    gaode: GaodeClient,
    rng: random.Random,
) -> list[str]:
    if not gaode.enabled:
        raise ProfileEnrichError(
            "Gaode API is disabled (no key configured); cannot geocode home "
            "search centers. Configure GAODE_* keys in .env."
        )
    try:
        city_geo = gaode.geocode(city, city=city)
        city_center = city_geo["location"]
        # One center (city centroid) is enough: the 8km search around it already
        # returns ~25 residential candidates for the LLM to choose from. The old
        # 3-center fan-out tripled Gaode calls without matching eval's tight
        # store-to-anchor geography (median 1.9km).
        return [city_center]
    except Exception:
        return []


def _anchor_payload(anchor: Anchor | None) -> dict[str, Any] | None:
    if anchor is None:
        return None
    return {
        "anchor_id": anchor.anchor_id,
        "name": anchor.name,
        "address": anchor.address,
        "district": anchor.district,
        "longitude": anchor.longitude,
        "latitude": anchor.latitude,
    }


def _work_keyword(occupation: str) -> str:
    for key, value in WORK_KEYWORDS.items():
        if key in occupation:
            return value
    return "写字楼"


def _spending_profile(profile: dict[str, str], rng: random.Random) -> dict[str, Any]:
    age = profile.get("年龄段", "")
    quality_first = "品质" in profile.get("性格", "")
    if quality_first or age in {"30~35", "35~40", "40~45"}:
        lunch = rng.choice(["30~55元", "35~65元", "40~80元"])
        weekend = rng.choice(["90~180元", "120~220元"])
    else:
        lunch = rng.choice(["18~35元", "20~40元", "25~45元"])
        weekend = rng.choice(["60~120元", "80~150元"])
    return {
        "早餐预算": rng.choice(["10~25元", "15~30元"]),
        "工作日午晚餐预算": lunch,
        "休息日午晚餐预算": weekend,
        "评分偏好": rng.choice(["4.3分以上", "4.5分以上", "4.7分以上"]),
        "配送时长偏好": rng.choice(["30分钟内", "35分钟内", "45分钟内"]),
    }


def _clean_city(city: str) -> str:
    if "佛山惠州" in city:
        return "佛山"
    # Python 3.8 兼容：removesuffix 在 3.9 才引入
    if city.endswith("市"):
        return city[:-1]
    return city


def _full_address(city: str, district: str, address: str, name: str) -> str:
    prefix = city
    if district and district not in address:
        prefix += district
    return f"{prefix}{address}{name}"


def _offset_location(
    location: str,
    rng: random.Random,
    min_km: float = 5.0,
    max_km: float = 15.0,
) -> str:
    longitude_str, latitude_str = location.split(",", 1)
    longitude = float(longitude_str)
    latitude = float(latitude_str)

    distance_km = rng.uniform(min_km, max_km)
    angle = rng.uniform(0.0, 2.0 * math.pi)
    distance_m = distance_km * 1000.0

    # 近似换算：纬度每度约 111.32km，经度按当前纬度缩放。
    delta_lat = (distance_m * math.sin(angle)) / 111320.0
    cos_lat = max(0.1, math.cos(math.radians(latitude)))
    delta_lng = (distance_m * math.cos(angle)) / (111320.0 * cos_lat)
    return f"{longitude + delta_lng:.6f},{latitude + delta_lat:.6f}"


def review_profiles_with_llm(
    profiles: list[dict[str, str]],
    profile_options: dict[str, list[str]],
    llm: LLMClient,
    profile_resampler: Callable[[int], dict[str, str]],
    max_attempts: int = 3,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """
    在用户画像生成后进行质量门控：
    1) reject: 认为画像严重不合理，直接拒绝并重采样
    2) repair: 返回修复后的画像
    3) pass: 直接通过

    No-fallback：连续 reject max_attempts 次后**跳过该 profile**，下游 task 数量
    随之减少；不再把多次被 reject 的画像 fallback_repair 硬塞进数据集。
    """
    reviewed: list[dict[str, str]] = []
    report: list[dict[str, Any]] = []
    for idx, original in enumerate(profiles, start=1):
        current = dict(original)
        attempts = 0
        logs: list[dict[str, Any]] = []
        accepted = False
        while attempts < max_attempts:
            result = _review_single_profile(current, profile_options, llm)
            decision = result["decision"]
            logs.append(
                {
                    "attempt": attempts + 1,
                    "decision": decision,
                    "reason": result.get("reason", ""),
                }
            )
            if decision == "pass":
                current = _normalize_profile(current, profile_options)
                accepted = True
                break
            if decision == "repair":
                repaired = result.get("repaired_profile") or {}
                current = _merge_and_normalize(original=current, repaired=repaired, profile_options=profile_options)
                accepted = True
                break
            attempts += 1
            current = profile_resampler(idx)
        if not accepted:
            logs.append(
                {
                    "attempt": max_attempts,
                    "decision": "skip",
                    "reason": "rejected_too_many_times",
                }
            )
            report.append(
                {
                    "user_id": original.get("用户id", f"U{idx:06d}"),
                    "original_profile": original,
                    "final_profile": None,
                    "review_logs": logs,
                }
            )
            print(
                f"[delivery synth] profile {idx} SKIPPED after {max_attempts} reject attempts",
                flush=True,
            )
            continue
        reviewed.append(current)
        report.append(
            {
                "user_id": current.get("用户id", f"U{idx:06d}"),
                "original_profile": original,
                "final_profile": current,
                "review_logs": logs,
            }
        )
    return reviewed, report


def _review_single_profile(
    profile: dict[str, str],
    profile_options: dict[str, list[str]],
    llm: LLMClient,
) -> dict[str, Any]:
    semantic = llm.complete_json(
        system_prompt=(
            "你是用户画像审查器。请审查该画像是否合理真实。"
            "你必须从三个决策中二选一输出：reject、repair、pass。"
            "reject 表示画像严重不合理且难以修复；"
            "repair 表示可修复并返回修复后画像；"
            "pass 表示画像合理直接通过。"
            "仅输出JSON，字段为 decision,reason,repaired_profile。"
            "当 decision=repair 时，repaired_profile 必须包含完整画像字段。"
            "所有字段值必须从给定的可选项中选择，或保留原值（仅地址类字段允许自由文本）。"
        ),
        user_payload={
            "profile": profile,
            "all_profile_options": profile_options,
        },
    )
    decision = semantic.get("decision")
    if not isinstance(decision, str) or decision not in ALLOWED_DECISIONS:
        # No-fallback：LLM 给出非法 decision 时，让上层把这次评审视为 reject 重采样，
        # 而不是默默 fallback_pass 把可能不合理的画像放进数据集。
        return {
            "decision": "reject",
            "reason": f"invalid_decision:{decision!r}",
            "repaired_profile": None,
        }
    return {
        "decision": decision,
        "reason": semantic.get("reason", ""),
        "repaired_profile": semantic.get("repaired_profile"),
    }


def _merge_and_normalize(
    original: dict[str, str],
    repaired: dict[str, Any],
    profile_options: dict[str, list[str]],
) -> dict[str, str]:
    merged = dict(original)
    if isinstance(repaired, dict):
        for key, value in repaired.items():
            if isinstance(value, str):
                merged[key] = value
    return _normalize_profile(merged, profile_options)


def _normalize_profile(profile: dict[str, str], profile_options: dict[str, list[str]]) -> dict[str, str]:
    normalized = dict(profile)
    enum_fields = ["职业", "性别", "年龄段", "常住地", "饮食禁忌", "家庭情况", "性格"]
    for field in enum_fields:
        allowed = profile_options.get(field) or []
        if not allowed:
            continue
        value = normalized.get(field)
        if value not in allowed:
            normalized[field] = allowed[0]
    normalized["用户id"] = normalized.get("用户id", "U000000")
    normalized["家庭住址"] = normalized.get("家庭住址", "")
    normalized["工作地址"] = normalized.get("工作地址", "")
    return normalized

