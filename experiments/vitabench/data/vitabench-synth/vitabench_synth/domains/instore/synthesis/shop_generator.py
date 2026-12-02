"""Instore shop generation: Gaode POI anchoring + LLM-driven product catalogs.

Mirrors the delivery domain's world-anchoring pattern: real POIs from Gaode
provide grounded shop names/addresses/coordinates; the LLM then synthesises
a per-shop product catalog that fits the (到综 / 到餐) category and the
sub_type's reservation/book mode.

Output shop schema is aligned to reference data (`data/vita/domains/instore/
tasks.json`) so synthetic tasks can be injected into the reference benchmark
without schema drift:

    shops[shop_id] = {
        "shop_id": str,                    # SYN_INSTORE_<task_idx>_S<idx>
        "shop_name": str,                  # from Gaode POI
        "score": float,                    # 4.0-5.0
        "location": {address, longitude, latitude},  # from Gaode POI
        "tags": list[str],                 # LLM (3-6 tags)
        "enable_book": bool,
        "book_price": float,               # 0 when enable_book=False
        "enable_reservation": bool,
        "category": "到综" | "到餐",
        "shop_type": "target" | "distraction",
        "distraction_reason": str,         # "" for target shops
        "products": [
            {
                "product_id": str,         # SYN_INSTORE_<task_idx>_S<idx>_P<idx>
                "name": str,
                "price": float,
                "shop_id": str,
                "tags": list[str],
                "quantity": int | null,
                "product_type": "target" | "distraction",
                "distraction_reason": str,
            },
            ...
        ],
    }

Hard-reject on Gaode/LLM failure: any failure raises
InstoreBlueprintSynthesisError so the orchestrator counts the task as skipped
rather than producing template-filled garbage.
"""

from __future__ import annotations

import math
import random
from typing import Any

from vitabench_synth.core.http_clients import GaodeClient, LLMClient


# Keyword groups for Gaode POI search, by instore category.
# Mirrors reference benchmark distribution (~54% 到综, ~46% 到餐).
_KEYWORDS_DAOZONG = [
    "健身房", "游泳馆", "瑜伽馆", "美容SPA", "按摩养生", "汗蒸",
    "舞蹈工作室", "陶艺工作室", "卡丁车", "射箭馆", "羽毛球馆", "乒乓球馆",
    "棋牌室", "桌游吧", "亲子乐园", "儿童乐园",
]
_KEYWORDS_DAOCAN = [
    "川菜", "粤菜", "湘菜", "鲁菜", "日料", "韩料",
    "火锅", "烤肉", "海鲜", "茶餐厅", "咖啡馆", "西餐",
]

# City centers used as Gaode `location` query anchor when profile only carries
# city name. Coordinates are city-center landmarks (天安门 / 人民广场 / etc.).
_CITY_CENTERS: dict[str, str] = {
    "北京": "116.4074,39.9042",
    "上海": "121.4737,31.2304",
    "广州": "113.2644,23.1291",
    "深圳": "114.0579,22.5431",
    "成都": "104.0668,30.5728",
    "杭州": "120.1551,30.2741",
    "西安": "108.9398,34.3416",
    "南京": "118.7969,32.0603",
    "天津": "117.3616,39.0851",
    "武汉": "114.3055,30.5928",
    "长沙": "112.9388,28.2282",
    "苏州": "120.5853,31.2989",
}

_DEFAULT_CITY_CENTER = "121.4737,31.2304"  # Shanghai fallback

# Per-task shop count: reference uses 4-10 (mean ~6).
SHOP_COUNT_MIN = 4
SHOP_COUNT_MAX = 10
DEFAULT_SHOP_COUNT = 6


def generate_shops_for_task(
    *,
    task_idx: int,
    shop_category: str,
    enable_reservation: bool,
    enable_book: bool,
    target_product_count: int,
    city: str,
    rng: random.Random,
    gaode: GaodeClient,
    llm: LLMClient,
    total_shops: int | None = None,
    distraction_products_per_shop: tuple[int, int] = (3, 8),
    home_location: str | None = None,
    evidence_variant: str | None = None,
) -> list[dict[str, Any]]:
    """Generate the full shop list for one instore task.

    Produces 1 target shop + (total_shops - 1) distraction shops, with
    target/distraction labelling on shops AND products. The target shop has
    `target_product_count` target products plus a few distractions; every
    distraction shop is all-distraction products.

    Args:
        task_idx: Task index used to namespace shop/product IDs.
        shop_category: "到综" or "到餐".
        enable_reservation: Target shop's reservation flag.
        enable_book: Target shop's book flag.
        target_product_count: Number of target products in the target shop.
        city: City name to anchor Gaode POI search.
        rng: Seeded RNG.
        gaode: Configured Gaode client (must be enabled).
        llm: Configured LLM client (any failure raises).
        total_shops: Total shop count (defaults to a sample in [4, 10]).
        distraction_products_per_shop: range for distraction shops' product counts.
        home_location: Optional "lng,lat" anchor (the user's real home coords
            from the enriched profile). When given, POI search centers here so
            shops sit near the user; otherwise falls back to the city center.
        evidence_variant: Optional store_product_evidence_binding variant
            (nearest / attribute_filter / same_store_multi / history_product_recall).
            Drives world structure so the binding constraint is verifiable:
            - "nearest": the target shop is pinned to the POI closest to
              home_location (otherwise "最近的那家" has no checkable answer).
            - "attribute_filter": a discriminating attribute is planted into the
              target shop's tags and negated in distraction shops' tags so the
              filter ("开业5年以上"/"有停车场") separates target from near-misses.
            Other variants are handled at the task/prompt layer, not here.
    """
    from .blueprint import InstoreBlueprintSynthesisError

    if not gaode.enabled:
        raise InstoreBlueprintSynthesisError(
            "Gaode API key is required for instore shop anchoring but missing. "
            "Set GAODE_WEB_SERVICE_API_KEY (or GAODE_GEOCODE_API_KEY + "
            "GAODE_SEARCH_API_KEY) in env vars."
        )
    if shop_category not in {"到综", "到餐"}:
        raise InstoreBlueprintSynthesisError(
            f"Unknown shop_category {shop_category!r}; expected 到综 or 到餐."
        )

    n_shops = total_shops if total_shops is not None else rng.randint(SHOP_COUNT_MIN, SHOP_COUNT_MAX)
    n_shops = max(2, min(SHOP_COUNT_MAX, n_shops))

    pois = _collect_instore_pois(
        gaode=gaode,
        city=city,
        category=shop_category,
        min_results=n_shops,
        rng=rng,
        home_location=home_location,
    )
    if len(pois) < n_shops:
        raise InstoreBlueprintSynthesisError(
            f"Only {len(pois)} POIs found for {shop_category} in {city}, "
            f"need {n_shops}. Try a larger city or different keywords."
        )
    selected = pois[:n_shops]

    # "nearest" evidence: the target shop (index 0) must be the POI closest to
    # the user's home, otherwise "最近的那家" is not a checkable constraint.
    if evidence_variant == "nearest" and home_location:
        anchor = _parse_lnglat(home_location)
        if anchor is not None:
            selected.sort(key=lambda p: _haversine_m(anchor, (p["longitude"], p["latitude"])))

    # An attribute planted into the target's tags + negated in distractors'.
    plant = _evidence_attribute(shop_category, rng) if evidence_variant == "attribute_filter" else None

    shops: list[dict[str, Any]] = []
    for shop_idx, poi in enumerate(selected, start=1):
        shop_id = f"SYN_INSTORE_{task_idx:04d}_S{shop_idx:02d}"
        is_target = shop_idx == 1

        if is_target:
            shop_enable_reservation = enable_reservation
            shop_enable_book = enable_book
            n_target_products = max(1, target_product_count)
            n_distraction_products = rng.randint(*distraction_products_per_shop)
        else:
            # Distraction shops: capability flags re-sampled so the agent has
            # to discriminate by content, not just by mode.
            shop_enable_reservation, shop_enable_book = _sample_distraction_capabilities(
                rng, target_reservation=enable_reservation, target_book=enable_book
            )
            n_target_products = 0
            n_distraction_products = rng.randint(*distraction_products_per_shop)

        catalog = _generate_shop_catalog_with_llm(
            llm=llm,
            shop_id=shop_id,
            poi=poi,
            shop_category=shop_category,
            enable_reservation=shop_enable_reservation,
            enable_book=shop_enable_book,
            n_target_products=n_target_products,
            n_distraction_products=n_distraction_products,
            is_target_shop=is_target,
        )

        shop_tags = list(catalog["shop_tags"])
        # attribute_filter evidence: deterministically plant the discriminating
        # tag on the target and its negation on distractors, so the filter
        # constraint is verifiable via instore_shop_search_recommend (which
        # reranks on shop_name+tags) and distractors are genuine near-misses.
        if plant is not None:
            tag = plant["target_tag"] if is_target else plant["distractor_tag"]
            if tag and tag not in shop_tags:
                shop_tags.append(tag)

        shop = {
            "shop_id": shop_id,
            "shop_name": poi["name"],
            "score": _score_for_shop(poi.get("rating"), is_target=is_target, rng=rng),
            "location": {
                "address": poi["address"] or f"{poi.get('city', city)}{poi.get('district', '')}",
                "longitude": poi["longitude"],
                "latitude": poi["latitude"],
            },
            "tags": shop_tags,
            "enable_book": shop_enable_book,
            "book_price": catalog["shop_book_price"] if shop_enable_book else 0,
            "enable_reservation": shop_enable_reservation,
            "category": shop_category,
            "shop_type": "target" if is_target else "distraction",
            "distraction_reason": "" if is_target else catalog["shop_distraction_reason"],
            "products": catalog["products"],
        }
        shops.append(shop)

    return shops


def _collect_instore_pois(
    *,
    gaode: GaodeClient,
    city: str,
    category: str,
    min_results: int,
    rng: random.Random,
    home_location: str | None = None,
) -> list[dict[str, Any]]:
    """Multi-keyword Gaode search to collect enough POI candidates.

    Anchors on the user's real home coordinates (home_location) when provided
    — this keeps shops near where the user lives and covers cities outside the
    _CITY_CENTERS table. Falls back to the city center otherwise.
    """
    keywords_pool = _KEYWORDS_DAOZONG if category == "到综" else _KEYWORDS_DAOCAN
    location = home_location or _CITY_CENTERS.get(city, _DEFAULT_CITY_CENTER)
    radius = 8000  # 8 km, matches delivery's radius.

    # Shuffle keyword order so different tasks pick different shop mixes.
    keywords = list(keywords_pool)
    rng.shuffle(keywords)

    seen_ids: set[str] = set()
    merged: list[dict[str, Any]] = []
    for keyword in keywords:
        try:
            page = gaode.search_around_all(
                location=location,
                keywords=keyword,
                radius=radius,
                max_records=25,
                page_size=25,
                sortrule="distance",
            )
        except Exception:
            # Skip transient keyword failures; we have many to try.
            continue
        for raw in page:
            normalized = gaode.normalize_poi(raw)
            if (
                not normalized["name"]
                or not normalized["address"]
                or normalized["longitude"] is None
                or normalized["latitude"] is None
            ):
                continue
            poi_id = normalized["id"]
            if poi_id in seen_ids:
                continue
            seen_ids.add(poi_id)
            merged.append(normalized)
            if len(merged) >= min_results * 3:
                # Keep a buffer so we can shuffle and pick.
                rng.shuffle(merged)
                return merged
    rng.shuffle(merged)
    return merged


def _parse_lnglat(s: str | None) -> tuple[float, float] | None:
    """Parse a 'lng,lat' string into (lng, lat) floats, or None."""
    if not s or "," not in s:
        return None
    try:
        lng_str, lat_str = s.split(",", 1)
        return (float(lng_str), float(lat_str))
    except (TypeError, ValueError):
        return None


def _haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in metres between two (lng, lat) points."""
    lng1, lat1 = a
    lng2, lat2 = b
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lng2 - lng1)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(h)))


# Discriminating attributes for the attribute_filter evidence variant. Each is a
# (target_tag, distractor_tag) near-miss pair: the target satisfies the filter,
# distractors fail it by one attribute. Phrasing mirrors reference tag style
# (e.g. "2019年开业", "免费停车场", "深夜营业至3点").
_EVIDENCE_ATTRS_COMMON = [
    {"key": "parking", "target_tag": "免费停车场", "distractor_tag": "无停车场"},
    {"key": "open_years", "target_tag": "开业8年老店", "distractor_tag": "新店开业1年"},
    {"key": "late_hours", "target_tag": "营业至凌晨03:00", "distractor_tag": "营业至22:00"},
    {"key": "private_room", "target_tag": "有独立包间", "distractor_tag": "仅大厅卡座"},
]
_EVIDENCE_ATTRS_DAOCAN = [
    {"key": "self_service", "target_tag": "全自助餐", "distractor_tag": "点餐制"},
]
_EVIDENCE_ATTRS_DAOZONG = [
    {"key": "new_facility", "target_tag": "设施全新", "distractor_tag": "设施陈旧"},
]


def _evidence_attribute(shop_category: str, rng: random.Random) -> dict[str, str]:
    """Pick one near-miss attribute pair to plant for attribute_filter evidence."""
    pool = list(_EVIDENCE_ATTRS_COMMON)
    pool += _EVIDENCE_ATTRS_DAOCAN if shop_category == "到餐" else _EVIDENCE_ATTRS_DAOZONG
    return rng.choice(pool)


def _sample_distraction_capabilities(
    rng: random.Random, *, target_reservation: bool, target_book: bool
) -> tuple[bool, bool]:
    """Pick (enable_reservation, enable_book) for a distraction shop.

    Distraction shops should mix capabilities so the agent has to read the
    instruction carefully instead of pattern-matching on shop mode. We
    sample three branches with equal weight: same as target, opposite mode,
    or both False (read-only listing).
    """
    branch = rng.choice(["same", "opposite", "neither"])
    if branch == "same":
        return target_reservation, target_book
    if branch == "opposite":
        return target_book, target_reservation
    return False, False


def _score_for_shop(
    poi_rating: float | None, *, is_target: bool, rng: random.Random
) -> float:
    """Score in 4.0-5.0 range, slight bias for target shop."""
    if poi_rating is not None and 4.0 <= poi_rating <= 5.0:
        return round(poi_rating, 1)
    base_lo, base_hi = (4.4, 4.9) if is_target else (4.0, 4.7)
    return round(rng.uniform(base_lo, base_hi), 1)


def _generate_shop_catalog_with_llm(
    *,
    llm: LLMClient,
    shop_id: str,
    poi: dict[str, Any],
    shop_category: str,
    enable_reservation: bool,
    enable_book: bool,
    n_target_products: int,
    n_distraction_products: int,
    is_target_shop: bool,
) -> dict[str, Any]:
    """LLM-driven product catalog for a single shop.

    Output: {shop_tags, shop_book_price, shop_distraction_reason, products[]}.
    Hard-reject on LLM failure (any exception bubbles up).
    """
    from .blueprint import InstoreBlueprintSynthesisError

    n_products_total = n_target_products + n_distraction_products
    mode_hint = (
        "本店仅支持预约消费" if enable_reservation
        else "本店仅支持购买套餐券" if enable_book
        else "本店为只读展示，不支持预约/购买"
    )

    target_product_hint = (
        f"前 {n_target_products} 件商品标 product_type=\"target\"，必须与店铺主营类目高度相关、"
        "价格和数量合理（quantity 可以为正整数表示库存，也可以为 null 表示无限制）。"
        if n_target_products > 0
        else ""
    )

    prompt = (
        "你是 VitaBench 到店服务（instore）数据合成器。基于真实 POI 信息，生成"
        f"该店铺的商品目录。店铺类型：{shop_category}（{mode_hint}）。"
        "只输出 JSON。字段：shop_tags（数组，3–6 个简短中文标签），shop_book_price（数字，"
        f"{'enable_book=True 时为人均最低套餐价' if enable_book else '本店 enable_book=False，固定为 0'}），"
        "shop_distraction_reason（字符串，目标店铺为空字符串；干扰店铺写一句中文说明为何不应被选中——"
        "如品类不匹配、价格档位过高、距离过远、不支持目标模式等），products（数组）。"
        f"products 共 {n_products_total} 件。{target_product_hint}"
        f"剩余 {n_distraction_products} 件 product_type=\"distraction\"，每件需配上"
        " distraction_reason（一句中文说明为何不应被选中：份量/人数不符、价格档位偏离、不是目标品类、库存为 0 等）。"
        "每件商品含字段：name（中文，避免占位符），price（数字），tags（数组 1–4 个），"
        "quantity（整数库存或 null），product_type，distraction_reason。"
        "商品要符合店铺主营：到综场景常见课程/体验券/套餐/月卡，价格 30–2000 元；"
        "到餐场景常见单/双/多人餐、套餐、酒水、加菜，价格 50–800 元。"
        "目标店铺的目标商品 distraction_reason 留空字符串。"
    )

    user_payload = {
        "poi": {
            "name": poi["name"],
            "address": poi["address"],
            "city": poi["city"],
            "district": poi["district"],
            "tag": poi["tag"],
            "type": poi["type"],
        },
        "shop_id": shop_id,
        "shop_category": shop_category,
        "is_target_shop": is_target_shop,
        "enable_reservation": enable_reservation,
        "enable_book": enable_book,
        "n_target_products": n_target_products,
        "n_distraction_products": n_distraction_products,
    }

    try:
        result = llm.complete_json(
            system_prompt=prompt,
            user_payload=user_payload,
        )
    except Exception as exc:
        raise InstoreBlueprintSynthesisError(
            f"LLM call failed for shop catalog {shop_id}: {exc}"
        ) from exc

    if not isinstance(result, dict):
        raise InstoreBlueprintSynthesisError(
            f"LLM returned non-dict for catalog {shop_id}: {type(result).__name__}"
        )

    # Some models wrap the whole payload under a single envelope key
    # (e.g. {"answer": {shop_tags, products, ...}}). Unwrap it so the field
    # reads below work; otherwise products look "missing" and the task is
    # hard-rejected even though the LLM produced a valid catalog.
    if "products" not in result and "shop_tags" not in result:
        for env_key in ("answer", "response", "result", "data", "output"):
            inner = result.get(env_key)
            if isinstance(inner, dict) and ("products" in inner or "shop_tags" in inner):
                result = inner
                break

    raw_products = result.get("products") or []
    if not isinstance(raw_products, list) or len(raw_products) < 1:
        raise InstoreBlueprintSynthesisError(
            f"LLM returned no products for {shop_id}: {result}"
        )

    products: list[dict[str, Any]] = []
    for p_idx, raw in enumerate(raw_products[:n_products_total], start=1):
        if not isinstance(raw, dict):
            continue
        product_id = f"{shop_id}_P{p_idx:02d}"
        product_type = "target" if (is_target_shop and p_idx <= n_target_products) else "distraction"
        quantity = _coerce_quantity(raw.get("quantity"))
        # Target products are the items the user is required to buy, so quantity=0
        # is self-contradictory (required quantity ≥1 > 0 fails inventory closure).
        # Promote a zero/exhausted target product to unlimited stock. Distraction
        # products may legitimately be out of stock (that can be their distractor).
        if product_type == "target" and quantity == 0:
            quantity = None
        product = {
            "product_id": product_id,
            "name": str(raw.get("name") or "").strip(),
            "price": _coerce_number(raw.get("price")),
            "shop_id": shop_id,
            "tags": _coerce_tag_list(raw.get("tags")),
            "quantity": quantity,
            "product_type": product_type,
            "distraction_reason": (
                "" if product_type == "target" else str(raw.get("distraction_reason") or "").strip()
            ),
        }
        if not product["name"]:
            raise InstoreBlueprintSynthesisError(
                f"Product missing name in {shop_id}: {raw}"
            )
        products.append(product)

    if len(products) < n_products_total:
        raise InstoreBlueprintSynthesisError(
            f"Only {len(products)} valid products for {shop_id}, need {n_products_total}."
        )

    target_count = sum(1 for p in products if p["product_type"] == "target")
    if is_target_shop and target_count != n_target_products:
        raise InstoreBlueprintSynthesisError(
            f"Target shop {shop_id} produced {target_count} target products, "
            f"expected {n_target_products}."
        )
    if not is_target_shop and target_count != 0:
        raise InstoreBlueprintSynthesisError(
            f"Distraction shop {shop_id} produced target products: {target_count}."
        )

    return {
        "shop_tags": _coerce_tag_list(result.get("shop_tags")) or [shop_category],
        "shop_book_price": _coerce_number(result.get("shop_book_price")) if enable_book else 0,
        "shop_distraction_reason": str(result.get("shop_distraction_reason") or "").strip(),
        "products": products,
    }


def _coerce_number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _coerce_quantity(value: Any) -> int | None:
    if value is None:
        return None
    try:
        n = int(value)
        return n if n >= 0 else None
    except (TypeError, ValueError):
        return None


def _coerce_tag_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        s = str(item or "").strip()
        if s:
            out.append(s)
    return out


def validate_shop_constraints(shop: dict[str, Any]) -> None:
    """Validate a generated shop against reference-schema constraints.

    Re-checks invariants the LLM is supposed to honor (mode mutual exclusion,
    products non-empty, no template placeholders) so a malformed catalog
    never silently leaks into the task. Raises InstoreBlueprintSynthesisError
    on violation.
    """
    from .blueprint import InstoreBlueprintSynthesisError

    if shop.get("enable_book") and shop.get("enable_reservation"):
        raise InstoreBlueprintSynthesisError(
            f"Shop {shop.get('shop_id')} cannot have both enable_book=True and "
            "enable_reservation=True; reservation modes are mutually exclusive."
        )

    products = shop.get("products") or []
    if not products:
        raise InstoreBlueprintSynthesisError(
            f"Shop {shop.get('shop_id')} must have at least one product."
        )

    name = str(shop.get("shop_name") or "")
    placeholder_tokens = ("xxx", "店铺", "商家", "template", "placeholder")
    if any(tok in name.lower() for tok in placeholder_tokens):
        raise InstoreBlueprintSynthesisError(
            f"Shop name looks like a template placeholder: {name!r}"
        )

    location = shop.get("location") or {}
    if not isinstance(location, dict):
        raise InstoreBlueprintSynthesisError(
            f"Shop {shop.get('shop_id')} has malformed location: {location!r}"
        )
    if not location.get("address") or len(str(location.get("address"))) < 6:
        raise InstoreBlueprintSynthesisError(
            f"Shop {shop.get('shop_id')} address too short: {location.get('address')!r}"
        )
    if location.get("longitude") is None or location.get("latitude") is None:
        raise InstoreBlueprintSynthesisError(
            f"Shop {shop.get('shop_id')} missing coordinates."
        )
