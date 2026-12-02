from __future__ import annotations

import math
import random
import re
from typing import Any

from ....core.http_clients import GaodeClient, LLMClient
from .context import context_for_llm


class ServiceDBSynthError(Exception):
    """Raised when service DB synthesis cannot produce quality data (e.g. no POIs found)."""


FOOD_KEYWORD = "美食"

REALISTIC_STORE_TAGS = [
    "可堂食", "连锁店", "分量足", "食材新鲜", "干净卫生",
    "美团专送", "包装好", "出餐快", "正宗", "价格实惠",
]

PRODUCT_ATTRIBUTE_TEMPLATES: dict[str, list[list[str]]] = {
    "spice": [
        ["不辣", "微辣", "中辣", "特辣", "重辣"],
        ["不辣", "微辣", "中辣", "正常辣", "特辣", "变态辣"],
    ],
    "temperature": [
        ["热", "冰", "少冰", "去冰"],
        ["热", "温", "冰凉"],
        ["标准冰", "少冰", "去冰", "热"],
    ],
    "base": [
        ["粿条", "米粉", "面"],
        ["粿条", "米粉", "手工面", "桂林米粉"],
        ["细面", "宽面", "刀削面"],
    ],
    "size": [
        ["中杯", "大杯", "超大杯"],
        ["小份", "大份"],
    ],
    "cake_size": [
        ["4英寸", "8英寸"],
    ],
    "topping": [
        ["肉松", "椰蓉", "海苔", "紫薯", "黑芝麻", "奥利奥"],
        ["加蛋", "加肠", "加芝士"],
    ],
    "flavor": [
        ["蒜蓉", "麻辣", "十三香"],
        ["番茄酱", "甜面酱", "沙拉酱"],
        ["原味", "咖喱", "黑椒"],
    ],
    "sweetness": [
        ["无糖", "少糖", "半糖", "标准糖", "多糖"],
    ],
}

KEYWORD_TO_ATTRIBUTE_TYPE: list[tuple[list[str], str]] = [
    (["小龙虾", "炒", "烤", "麻辣", "火锅", "烧烤", "串"], "spice"),
    (["奶茶", "咖啡", "饮品", "茶", "拿铁", "果茶", "柠檬"], "temperature"),
    (["奶茶", "咖啡", "饮品", "茶", "拿铁", "果茶"], "sweetness"),
    (["粉", "米线", "面", "米粉", "粿条", "刀削"], "base"),
    (["蛋糕", "生日"], "cake_size"),
    (["奶茶", "咖啡", "果汁", "柠檬水"], "size"),
    (["麻糍", "饭团", "手抓饼", "煎饼", "卷饼"], "topping"),
    (["小龙虾", "鸡翅", "虾", "排骨"], "flavor"),
]


def build_delivery_service_db(
    profile: dict[str, Any],
    gaode: GaodeClient,
    llm: LLMClient,
    rng: random.Random,
    stores_per_task: int = 8,
    delivery_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if delivery_context and isinstance(delivery_context.get("address_targets"), list):
        return _build_multi_location_service_db(
            profile=profile,
            gaode=gaode,
            llm=llm,
            rng=rng,
            stores_per_task=stores_per_task,
            blueprint=delivery_context,
        )
    center = _center_for_context(profile, delivery_context)
    location = f"{center.get('longitude', 121.4737)},{center.get('latitude', 31.2304)}"
    keywords = (delivery_context or {}).get("query_keywords") or [FOOD_KEYWORD]
    pois = _collect_food_pois(gaode, location, rng, keywords=keywords, min_results=stores_per_task)
    if not pois:
        raise ServiceDBSynthError(
            f"No POIs found for location={location} keywords={keywords}. "
            "Gaode API may be disabled or the location has no nearby food POIs."
        )
    selected = pois[:stores_per_task]

    semantic = llm.complete_json(
        system_prompt=(
            "你是生活服务数据合成器。请基于真实POI信息，生成外卖店铺商品。"
            "只输出JSON，字段为 stores，stores是数组；每个store含name,tags,products；"
            "products数组每项含name,price,tags,attributes。每个店铺1-3个商品即可。"
            "attributes是该商品的可选规格选项，直接列出可选值（不要加维度前缀），"
            "例如['不辣','微辣','中辣','特辣']、['热','冰','少冰','去冰']、"
            "['无糖','少糖','半糖','标准糖']、['粿条','米粉','面']等；"
            "没有可选规格的商品attributes为空列表。"
            "商品要符合本次生活场景：工作午餐应像办公室附近能快速送达的正餐；"
            "家庭晚餐/周末可出现多人份、孩子不辣、甜品饮品等；早餐/夜宵要符合时段。"
            "不要给所有商品都加清淡不辣标签，必须保留一些只满足部分条件的干扰项。"
            "store的tags最多1个，大部分为空列表；product的tags最多1个，大部分为空列表。"
            + _category_service_db_prompt(delivery_context)
        ),
        user_payload={
            "profile": _compact_profile(profile),
            "delivery_context": context_for_llm(delivery_context) if delivery_context else None,
            "pois": [
                {
                    "name": poi["name"],
                    "address": poi.get("address"),
                    "city": poi.get("city"),
                    "district": poi.get("district"),
                    "type": poi.get("type"),
                    "tag": poi.get("tag"),
                    "cost": poi.get("cost"),
                    "rating": poi.get("rating"),
                    "open_time": poi.get("open_time"),
                    "longitude": poi.get("longitude"),
                    "latitude": poi.get("latitude"),
                }
                for poi in selected
            ],
        },
    )
    service_db = _assemble_stores(profile, selected, semantic, rng, delivery_context=delivery_context)
    # After dropping empty-product stores, a usable catalog must retain at least
    # one store with products; otherwise downstream (build_history, target order
    # selection) has nothing to work with. Fail soft so the orchestrator skips
    # this task rather than crashing the whole batch.
    if not service_db.get("stores"):
        raise ServiceDBSynthError(
            "LLM returned no usable store specs (all stores had zero products) "
            f"for location={location} keywords={keywords}."
        )
    return service_db


def _build_multi_location_service_db(
    profile: dict[str, Any],
    gaode: GaodeClient,
    llm: LLMClient,
    rng: random.Random,
    stores_per_task: int,
    blueprint: dict[str, Any],
) -> dict[str, Any]:
    all_stores: dict[str, Any] = {}
    targets = blueprint.get("address_targets") or []
    per_target = max(3, stores_per_task // max(1, len(targets)))
    for target_idx, target in enumerate(targets):
        context = _context_for_target(blueprint, target)
        partial = build_delivery_service_db(
            profile=profile,
            gaode=gaode,
            llm=llm,
            rng=rng,
            stores_per_task=per_target,
            delivery_context=context,
        )
        for store_id, store in partial["stores"].items():
            merged_id = _gen_store_id(rng)
            cloned = dict(store)
            cloned["store_id"] = merged_id
            cloned["address_id"] = target.get("address_id")
            cloned["delivery_target"] = {
                "address_id": target.get("address_id"),
                "label": target.get("label"),
                "recipient": target.get("recipient"),
            }
            cloned_products = []
            for pidx, product in enumerate(store.get("products", [])):
                product_clone = dict(product)
                product_clone["store_id"] = merged_id
                product_clone["product_id"] = _gen_product_id(rng)
                cloned_products.append(product_clone)
            cloned["products"] = cloned_products
            all_stores[merged_id] = cloned
    return {"stores": all_stores}


def _context_for_target(blueprint: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    base = dict(blueprint.get("base_context") or {})
    base["location"] = target.get("location") or base.get("location")
    base["anchor"] = target.get("anchor") or base.get("anchor")
    base["participants"] = [target.get("recipient") or "自己"]
    base["query_keywords"] = target.get("keywords") or base.get("query_keywords") or ["美食"]
    base["address_id"] = target.get("address_id")
    return base


def _is_food_poi(poi: dict[str, Any]) -> bool:
    """判断 POI 是否餐饮类（高德 typecode 餐饮服务=05 开头；或 type/tag 含餐饮语义）。

    用于过滤掉按关键词搜回的非餐饮 POI（美容会所/停车场/超市/服装店等），
    避免合成出"美容养生会所卖烤羊排""停车场卖麻辣烫"这类不真实的店。
    详见缺口4 schema 污染（店名-商品不搭）。
    """
    tc = str(poi.get("typecode") or "")
    if tc:
        # 有高德 typecode：以它为准。餐饮服务大类 = 05 开头。
        return tc.startswith("05")
    # typecode 缺失：退到 type/tag 餐饮语义；再退到非餐饮业态词排除（宁可漏放也别误杀）
    blob = str(poi.get("type") or "") + str(poi.get("tag") or "")
    if "餐饮" in blob:
        return True
    nonfood = ("美容", "美发", "发型", "养生", "会所", "民宿", "酒店", "停车",
               "超市", "便利店", "服装", "女装", "男装", "鞋", "药店", "银行",
               "健身", "网咖", "网吧", "档案", "警务", "政府", "地产", "通讯",
               "数码", "汽车", "维修", "母婴", "宠物")
    main = re.sub(r"[（(].*?[)）]", "", str(poi.get("name") or ""))
    if any(k in main for k in nonfood):
        return False
    return True


def _collect_food_pois(
    gaode: GaodeClient,
    location: str,
    rng: random.Random,
    keywords: list[str] | None = None,
    min_results: int = 3,
) -> list[dict[str, Any]]:
    """搜周边餐饮 POI，确保候选池里每个 keyword 都有足够代表。

    历史问题：此前累计 POI ≥ min_results 就整体 break，导致 keywords=['火锅','烤鱼']
    时只搜了 '火锅' 就停，候选池全是火锅店；下游 task LLM 给 op_id 'OP_烤鱼' 选店时
    grounding 必然失败 -> hard-reject。改为每个真品类单独配额，全部达标才退出。
    """
    # World anchoring is mandatory: never silently degrade to a fabricated world.
    # The orchestrator preflights gaode.enabled, so this is a defensive backstop.
    if not gaode.enabled:
        raise ServiceDBSynthError(
            "Gaode API is disabled (no key configured); refusing to synthesize a "
            "fabricated store world. Configure GAODE_* keys in .env."
        )
    seen: set[str] = set()
    pois: list[dict[str, Any]] = []
    nonfood: list[dict[str, Any]] = []  # 兜底：非餐饮 POI，仅在餐饮 POI 不足 min_results 时补
    # Eval stores sit ~2km from the anchor (median 1.9km, 94% within 5km), so a
    # single 5km/25 pass is the default; escalate to 10km only if we still lack
    # the minimum, and stop searching keywords as soon as we have enough.
    search_configs = [
        {"radius": 5000, "max_records": 25},
        {"radius": 10000, "max_records": 25},
    ]
    user_keywords = list(keywords or [])
    real_keywords = [kw for kw in user_keywords if kw and kw != FOOD_KEYWORD]

    # 每个真品类的配额：保证候选池里每个品类都有代表，下游 task LLM 才能 ground
    # 跨菜系的 op。FOOD_KEYWORD 作为通配兜底，不参与配额、仅在总量仍不足时补量。
    quota_per_keyword = max(2, min_results // max(1, len(real_keywords)))
    keyword_counts: dict[str, int] = {kw: 0 for kw in real_keywords}

    def _consume(keyword: str, config: dict[str, Any], count_for: str | None) -> None:
        """搜一批 POI 进 pois/nonfood；count_for 非空时累加该 keyword 的配额计数，
        达标后立即停止本次搜索（其他 keyword 继续走外层循环）。"""
        try:
            for raw in gaode.search_around_all(
                location=location,
                keywords=keyword,
                radius=config["radius"],
                max_records=config["max_records"],
                page_size=25,
                sortrule="distance",
            ):
                poi = gaode.normalize_poi(raw)
                if not poi["id"] or poi["id"] in seen or not poi["name"]:
                    continue
                seen.add(poi["id"])
                if _is_food_poi(poi):
                    pois.append(poi)
                    if count_for is not None:
                        keyword_counts[count_for] += 1
                        if keyword_counts[count_for] >= quota_per_keyword:
                            return
                else:
                    nonfood.append(poi)
        except Exception:
            return

    # Phase 1: each real keyword must reach its quota; escalate radius if needed.
    for config in search_configs:
        for keyword in real_keywords:
            if keyword_counts[keyword] >= quota_per_keyword:
                continue
            _consume(keyword, config, count_for=keyword)
        if real_keywords and all(
            keyword_counts[kw] >= quota_per_keyword for kw in real_keywords
        ):
            break

    # Phase 2: top up to min_results with the FOOD_KEYWORD wildcard. Some keywords
    # may still be short of quota (rare品类 in small towns); we let those tasks
    # proceed and rely on the downstream grounding-check to reject the truly
    # unsolvable ones, rather than padding the pool with off-category stores.
    if len(pois) < min_results:
        for config in search_configs:
            if len(pois) >= min_results:
                break
            _consume(FOOD_KEYWORD, config, count_for=None)

    # Phase 3: still short → fall back to non-food POIs (world-anchoring beats
    # purity; the alternative is returning empty and crashing the whole task).
    if len(pois) < min_results and nonfood:
        pois.extend(nonfood[: min_results - len(pois)])

    unmet = [kw for kw in real_keywords if keyword_counts[kw] < quota_per_keyword]
    if unmet:
        print(
            f"[delivery synth][_collect_food_pois] WARN keywords below quota "
            f"(quota={quota_per_keyword}, location={location}): "
            f"{ {kw: keyword_counts[kw] for kw in unmet} }",
            flush=True,
        )

    rng.shuffle(pois)
    return pois


def _assemble_stores(
    profile: dict[str, Any],
    pois: list[dict[str, Any]],
    semantic: dict[str, Any],
    rng: random.Random,
    delivery_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    semantic_stores = semantic.get("stores") or []
    stores: dict[str, Any] = {}
    center = _center_for_context(profile, delivery_context)
    safe_idx = rng.randrange(len(pois)) if pois else 0
    for idx, poi in enumerate(pois):
        spec = semantic_stores[idx] if idx < len(semantic_stores) else {}
        store_id = _gen_store_id(rng)
        score = poi.get("rating") or round(rng.uniform(4.2, 4.9), 1)
        products = _products_for_store(store_id, poi, spec, rng)
        # The LLM may return fewer store specs than POIs; the surplus POIs get an
        # empty spec and thus zero products. A store with no products has no real
        # counterpart in the eval env and crashes build_history's rng.choice over
        # products, so drop it instead of shipping an empty storefront.
        if not products:
            continue
        if idx == safe_idx:
            merged_tags = set(products[0].get("tags") or [])
            merged_tags.update(_target_tags_for_context(delivery_context))
            products[0]["tags"] = sorted(merged_tags)
        stores[store_id] = {
            "name": poi["name"],
            "store_id": store_id,
            "score": round(float(score), 1),
            "location": {
                "address": poi["address"],
                "latitude": poi["latitude"],
                "longitude": poi["longitude"],
            },
            "distance_m": _distance_m(
                center.get("latitude"),
                center.get("longitude"),
                poi.get("latitude"),
                poi.get("longitude"),
            ),
            "tags": spec.get("tags") or _store_tags(idx, rng),
            "products": products,
        }
    return {"stores": stores}


def _products_for_store(
    store_id: str,
    poi: dict[str, Any],
    spec: dict[str, Any],
    rng: random.Random,
) -> list[dict[str, Any]]:
    raw_products = spec.get("products") or []
    if not raw_products:
        return []
    max_products = rng.randint(1, 3)
    products: list[dict[str, Any]] = []
    for idx, product in enumerate(raw_products[:max_products]):
        price = product.get("price") or poi.get("cost") or rng.randint(18, 58)
        product_id = _gen_product_id(rng)
        attributes = product.get("attributes") or []
        if not attributes:
            attributes = _infer_attributes_from_name(
                product.get("name") or "", rng,
            )
        products.append(
            {
                "name": product.get("name") or f"{poi['name']}招牌套餐",
                "product_id": product_id,
                "store_id": store_id,
                "store_name": poi["name"],
                "price": round(float(price), 2),
                "quantity": 9999,
                "tags": product.get("tags") or [],
                "attributes": attributes,
            }
        )
    return products


def _infer_attributes_from_name(name: str, rng: random.Random) -> list[str]:
    for keywords, attr_type in KEYWORD_TO_ATTRIBUTE_TYPE:
        if any(kw in name for kw in keywords):
            templates = PRODUCT_ATTRIBUTE_TEMPLATES.get(attr_type, [])
            if templates:
                return list(rng.choice(templates))
    return []



def _store_tags(idx: int, rng: random.Random) -> list[str]:
    if rng.random() < 0.75:
        return []
    return [rng.choice(REALISTIC_STORE_TAGS)]


def _compact_profile(profile: dict[str, Any]) -> dict[str, Any]:
    keys = ["职业", "年龄段", "家庭情况", "饮食禁忌", "消费画像"]
    return {key: profile.get(key) for key in keys}


def _center_for_context(
    profile: dict[str, Any],
    delivery_context: dict[str, Any] | None,
) -> dict[str, Any]:
    if delivery_context and isinstance(delivery_context.get("location"), dict):
        return delivery_context["location"]
    return profile.get("工作坐标") or profile.get("家庭坐标") or {}


def _target_tags_for_context(delivery_context: dict[str, Any] | None) -> list[str]:
    context_type = (delivery_context or {}).get("context_type")
    if context_type in {"home_family_dinner", "weekend_home_meal"}:
        return ["两人食"]
    if context_type == "breakfast_at_home":
        return ["一人份"]
    if context_type == "late_snack_at_home":
        return []
    return []


def _category_service_db_prompt(delivery_context: dict[str, Any] | None) -> str:
    """Service-DB guidance keyed on the recipe_v5 skeleton + injections.

    Every task now carries a product-content constraint (three-piece pack), so
    the multi-spec / distractor guidance applies broadly; third-party POI
    centering applies to the single_third_party sub_type; a store constraint
    injection asks for satisfying + violating candidate stores.
    """
    if not delivery_context:
        return ""
    sub_type = delivery_context.get("sub_type")
    injections = delivery_context.get("injections") or {}
    parts: list[str] = [
        "\n重要：目标商品应有多种规格选项（如辣度、温度、甜度、杯型、主食类型），"
        "并包含'错误'规格的干扰商品（有冰的、有辣的、大份的），让模型学到选择正确规格。"
    ]
    if sub_type == "single_third_party":
        parts.append(
            "本任务送往第三方地址（朋友家/酒店/客户处），POI 搜索应围绕第三方收货地址，"
            "而非用户家/公司附近。"
        )
    if injections.get("store_constraint"):
        parts.append(
            "本任务含商家约束（评分/非连锁/品牌/榜单），候选店铺中必须同时存在满足与不满足"
            "该约束的店，作为干扰项。"
        )
    return "\n".join(parts)


def _gen_store_id(rng: random.Random) -> str:
    part1 = "".join(str(rng.randint(0, 9)) for _ in range(17))
    part2 = "".join(str(rng.randint(0, 9)) for _ in range(5))
    return f"S{part1}_S{part2}"


def _gen_product_id(rng: random.Random) -> str:
    part1 = "".join(str(rng.randint(0, 9)) for _ in range(17))
    part2 = "".join(str(rng.randint(0, 9)) for _ in range(5))
    return f"S{part1}_P{part2}"


def _distance_m(
    lat1: float | None,
    lon1: float | None,
    lat2: float | None,
    lon2: float | None,
) -> int | None:
    if None in (lat1, lon1, lat2, lon2):
        return None
    radius = 6371000
    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    d_phi = math.radians(float(lat2) - float(lat1))
    d_lambda = math.radians(float(lon2) - float(lon1))
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return int(radius * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)))
