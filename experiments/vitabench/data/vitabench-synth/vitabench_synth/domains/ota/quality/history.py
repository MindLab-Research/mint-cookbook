"""OTA user_historical_behaviors synthesis.

Builds the 5 OTA-specific history fields that the agent uses to ground a user's
travel preferences, matching the official benchmark schema:

  常消费酒店价格带   (str)   — typical hotel price band
  常浏览酒店档次     (dict)  — browsed hotel tier distribution (percent)
  已支付品牌情况     (dict)  — paid hotel-brand distribution (percent)
  已支付交通情况     (dict)  — route -> {价格范围, 交通方式}
  景区消费情况       (dict)  — scenic-type spend distribution (percent)

Sampling is conditioned on the profile (年龄段 / 职业 / 家庭情况) so the history
reads realistically — e.g. a senior technical professional skews to a higher
price band, a family-with-kids skews scenic spend toward theme parks.

Distribution anchors were extracted from the official 100 OTA tasks (all 5
fields present in 100/100):
  价格带:  500~1000元 (63%), 300~500元 (29%), tail bands rare
  品牌池:  全季 亚朵 维也纳 如家 桔子 汉庭 华住 7天 锦江之星 ...
  酒店档次: 舒适型/三星级/四星级/经济型/豪华型/五星级
  交通方式: 高铁/动车 (主), 飞机, 长途汽车, 自驾
  景区类型: 自然景观/展览馆/人文古迹/公园/主题乐园/温泉景区 ...
"""

from __future__ import annotations

import random
from typing import Any


# ===== Distribution anchors (from official 100 OTA tasks) =====

_PRICE_BANDS = ["200~400元", "300~500元", "500~1000元", "800~1500元", "1500元以上"]

# Hotel brands grouped by tier, used to sample 已支付品牌情况 consistent with
# the user's price band. Names match the official brand pool.
_BRANDS_ECONOMY = ["如家", "汉庭", "7天", "锦江之星", "格林豪泰", "速8"]
_BRANDS_MIDSCALE = ["全季", "亚朵", "维也纳", "桔子", "华住", "麗枫"]
_BRANDS_LUXURY = ["希尔顿", "万豪", "香格里拉", "喜来登"]

_HOTEL_TIERS = ["经济型酒店", "三星级酒店", "舒适型酒店", "四星级酒店", "豪华型酒店", "五星级酒店"]

_TRANSPORT_MODES = ["高铁/动车", "飞机", "长途汽车", "自驾"]

_SCENIC_TYPES = [
    "自然景观（山水/湖泊/森林）",
    "展览馆（博物馆/美术馆）",
    "人文古迹",
    "公园",
    "主题乐园",
    "温泉景区",
    "旅游景区（山岳/海滨/生态等大型景区）",
    "动物园",
    "地标建筑",
    "特色村落/工业旅游/未归类项目",
]

# Common Chinese cities used to synthesize plausible past travel routes when the
# profile's home city is known. Kept small and well-known so routes read real.
_ROUTE_CITIES = [
    "北京", "上海", "广州", "深圳", "成都", "杭州", "西安", "南京",
    "重庆", "武汉", "青岛", "大连", "厦门", "长沙", "天津", "苏州",
]


def _has_kids(family: str) -> bool:
    """Return True only for profiles that explicitly indicate children."""
    if not family:
        return False
    if any(token in family for token in ("无孩", "没孩", "丁克")):
        return False
    return any(token in family for token in ("有娃", "有孩", "带娃", "孩子", "儿童", "亲子"))


def _has_family_companions(family: str) -> bool:
    """Return True for profiles likely traveling with family members."""
    if not family:
        return False
    return _has_kids(family) or any(token in family for token in ("老人", "父母", "夫妻", "已婚"))


# ===== Price band (conditioned on profile) =====

def _sample_price_band(profile: dict[str, Any], rng: random.Random) -> str:
    """Sample 常消费酒店价格带, biased by age band + occupation + family.

    Official skew: 500~1000元 dominant (63%), 300~500元 next (29%). We tilt the
    weight toward higher bands for higher-earning occupations / older users /
    families, toward lower bands for students and young singles.
    """
    age = profile.get("年龄段", "")
    occ = profile.get("职业", "")
    family = profile.get("家庭情况", "")

    # Base weights over _PRICE_BANDS (economy → luxury).
    weights = [10, 30, 45, 12, 3]

    high_earner = any(k in occ for k in ("经理", "总监", "医生", "律师", "工程师", "技术"))
    student = "学生" in occ
    senior = any(a in age for a in ("45", "50", "55", "60"))
    has_family = _has_family_companions(family)

    if high_earner:
        weights = [4, 18, 48, 22, 8]
    if student:
        weights = [35, 40, 20, 4, 1]
    if senior:
        weights = [w * m for w, m in zip(weights, [0.6, 0.9, 1.1, 1.3, 1.4])]
    if has_family:
        # Families lean to slightly larger rooms / higher band.
        weights = [w * m for w, m in zip(weights, [0.7, 0.9, 1.15, 1.25, 1.1])]

    return rng.choices(_PRICE_BANDS, weights=weights)[0]


def _price_band_to_tier_index(price_band: str) -> int:
    """Map a price band to a hotel-tier centroid index into _HOTEL_TIERS."""
    return {
        "200~400元": 1,    # 三星级
        "300~500元": 2,    # 舒适型
        "500~1000元": 3,   # 四星级
        "800~1500元": 4,   # 豪华型
        "1500元以上": 5,   # 五星级
    }.get(price_band, 2)


def _sample_distribution(items: list[str], k: int, rng: random.Random) -> dict[str, str]:
    """Pick k items and assign descending percentages summing to 100%."""
    k = min(k, len(items))
    chosen = rng.sample(items, k)
    # Descending integer weights, normalized to sum 100.
    raw = sorted((rng.randint(10, 40) for _ in range(k)), reverse=True)
    total = sum(raw)
    pcts = [round(r / total * 100) for r in raw]
    # Fix rounding drift so the percentages sum to exactly 100.
    drift = 100 - sum(pcts)
    pcts[0] += drift
    return {item: f"{p}%" for item, p in zip(chosen, pcts)}


def _build_hotel_tier_distribution(price_band: str, rng: random.Random) -> dict[str, str]:
    """常浏览酒店档次: 3-4 tiers centered on the price-band tier."""
    center = _price_band_to_tier_index(price_band)
    lo = max(0, center - 1)
    hi = min(len(_HOTEL_TIERS), center + 2)
    window = _HOTEL_TIERS[lo:hi]
    k = rng.randint(3, min(4, len(window))) if len(window) >= 3 else len(window)
    return _sample_distribution(window, k, rng)


def _build_brand_distribution(price_band: str, rng: random.Random) -> dict[str, str]:
    """已支付品牌情况: 5 brands drawn from tier-appropriate pools."""
    center = _price_band_to_tier_index(price_band)
    if center <= 1:
        pool = _BRANDS_ECONOMY + _BRANDS_MIDSCALE[:2]
    elif center <= 3:
        pool = _BRANDS_MIDSCALE + _BRANDS_ECONOMY[:3]
    else:
        pool = _BRANDS_LUXURY + _BRANDS_MIDSCALE[:3]
    k = min(5, len(pool))
    return _sample_distribution(pool, k, rng)


# ===== Transport history (route -> price/mode) =====

def _price_range_for_mode(mode: str, rng: random.Random) -> str:
    """Plausible price range string per transport mode."""
    if mode == "飞机":
        lo = rng.choice([600, 800, 1000, 1200])
        hi = lo + rng.choice([400, 600, 800])
    elif mode == "高铁/动车":
        lo = rng.choice([150, 300, 400, 550])
        hi = lo + rng.choice([100, 200, 300])
    elif mode == "长途汽车":
        lo = rng.choice([180, 240, 300])
        hi = lo + rng.choice([80, 120, 180])
    else:  # 自驾
        lo = rng.choice([200, 300, 400])
        hi = lo + rng.choice([100, 200, 300])
    return f"{lo}-{hi}元"


def _build_transport_history(
    home_city: str, rng: random.Random, n_routes: int = 4,
) -> dict[str, Any]:
    """已支付交通情况: home_city -> N destination routes with price/mode.

    We don't have geo distances at history-build time, and 长途汽车/自驾 read as
    absurd for long inter-city routes (e.g. 宁德-北京 80 元长途汽车). Since the
    destination pool is all major, mostly far-apart cities, we restrict modes to
    高铁/动车 and 飞机 (plausible for any city pair) and keep 长途汽车/自驾 as a
    rare minority only with a higher price floor so they never read as too cheap.
    """
    dests = [c for c in _ROUTE_CITIES if c != home_city]
    rng.shuffle(dests)
    out: dict[str, Any] = {}
    # 高铁/动车 dominant, 飞机 next; 长途汽车/自驾 rare (and price-floored below).
    modes = ["高铁/动车", "飞机", "长途汽车", "自驾"]
    for dest in dests[:n_routes]:
        mode = rng.choices(modes, weights=[60, 33, 4, 3])[0]
        out[f"{home_city}-{dest}"] = {
            "价格范围": _price_range_for_mode(mode, rng),
            "交通方式": mode,
        }
    return out


# ===== Scenic spend (conditioned on family) =====

def _build_scenic_distribution(profile: dict[str, Any], rng: random.Random) -> dict[str, str]:
    """景区消费情况: 5 scenic types; families skew toward theme parks / zoos."""
    family = profile.get("家庭情况", "")
    has_kids = _has_kids(family)

    kid_types = ["主题乐园", "动物园"]
    non_kid_types = [s for s in _SCENIC_TYPES if s not in kid_types]

    if has_kids:
        # Families with kids should reliably show kid-oriented scenic spend.
        rng.shuffle(non_kid_types)
        chosen = kid_types + non_kid_types[:3]
    else:
        # Non-family profiles should mostly surface non-kid scenic types, with
        # at most one kid-oriented type appearing as a minority preference.
        rng.shuffle(non_kid_types)
        chosen = non_kid_types[:5]
        if rng.random() < 0.25:
            insert_at = rng.randrange(len(chosen))
            chosen[insert_at] = rng.choice(kid_types)
    return _sample_distribution(chosen, 5, rng)


# ===== Top-level builder =====

def build_ota_history(profile: dict[str, Any], home_city: str, rng: random.Random) -> dict[str, Any]:
    """Build the full OTA user_historical_behaviors from an enriched profile.

    Merges the official base identity fields (用户id/职业/性别/年龄段/常住地/
    家庭住址/工作地址) with the 5 OTA-specific travel-history fields. All 5
    history fields are always present (matching official 100/100 coverage).
    """
    price_band = _sample_price_band(profile, rng)

    history: dict[str, Any] = {
        # Base identity fields (mirror official user_historical_behaviors).
        "用户id": profile.get("用户id", ""),
        "职业": profile.get("职业", ""),
        "性别": profile.get("性别", ""),
        "年龄段": profile.get("年龄段", ""),
        "常住地": profile.get("常住地") or home_city,
        "家庭住址": profile.get("家庭住址", ""),
        "工作地址": profile.get("工作地址", ""),
        # 5 OTA-specific travel-history fields.
        "常消费酒店价格带": price_band,
        "常浏览酒店档次": _build_hotel_tier_distribution(price_band, rng),
        "已支付品牌情况": _build_brand_distribution(price_band, rng),
        "已支付交通情况": _build_transport_history(home_city, rng),
        "景区消费情况": _build_scenic_distribution(profile, rng),
    }
    return history

