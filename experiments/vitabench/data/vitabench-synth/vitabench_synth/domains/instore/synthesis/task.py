"""Instore task synthesis with sub_type abstraction and phrasing_mix.

This module generates Instore tasks following the blueprint → task flow:
1. Design blueprint from profile + spec (CATEGORY_SPECS)
2. Sample phrasing variants based on spec's phrasing_axes
3. Generate Gaode-anchored shop catalogs (real POI + LLM products)
4. Build LLM prompt with phrasing constraints injected
5. Generate task instructions, rubrics, and required orders

Key differences from delivery/OTA:
- Sub_type built-in axes (not independent injection sampling)
- Phrasing_mix integrated from v1 (targeting GLM5.1 base failure modes)
- Hard-reject on any LLM/Gaode failure (any exception bubbles up)
- Shop schema aligned to reference benchmark (shop_id/shop_name/score/
  location/tags/products[product_id, product_type, ...])
"""

from __future__ import annotations

import random
from typing import Any

from ....core.http_clients import GaodeClient, LLMClient
from ....core.phrasing_mix import INSTORE_PHRASING_AXES, sample_phrasing
from .blueprint import CATEGORY_SPECS, InstoreBlueprintSynthesisError
from .shop_generator import generate_shops_for_task, validate_shop_constraints


def design_instore_blueprint_with_phrasing(
    profile: dict[str, Any],
    sub_type: str,
    rng: random.Random,
    *,
    task_idx: int,
    gaode: GaodeClient,
    llm: LLMClient,
    city: str | None = None,
) -> dict[str, Any]:
    """Design an Instore blueprint with phrasing variants and Gaode-anchored shops.

    Args:
        profile: User profile (enriched, Chinese keys; provides 常住地/家庭坐标)
        sub_type: The sub_type to generate (e.g., "fresh_complex")
        rng: Random number generator for reproducibility
        task_idx: Per-task index used to namespace shop/product IDs
        gaode: Gaode client (must be enabled; used for shop POI anchoring)
        llm: LLM client (hard-reject; used for product catalog gen)
        city: City override; defaults to profile["常住地"] then "上海"

    Returns:
        Blueprint dict with:
            - task_id (SYN_INSTORE_<task_idx>)
            - category (from spec's skeleton)
            - sub_type
            - spec_summary (the CATEGORY_SPECS entry)
            - phrasing_variant (sampled phrasing variants)
            - blueprint_data (shop/product/rubric configuration)
            - shop_profiles (list of reference-schema shop dicts)
            - profile (echoed back)

    Raises:
        InstoreBlueprintSynthesisError: If sub_type unknown or shop generation fails
    """
    if sub_type not in CATEGORY_SPECS:
        raise InstoreBlueprintSynthesisError(
            f"Unknown sub_type {sub_type!r}. "
            f"Available: {sorted(CATEGORY_SPECS.keys())}"
        )

    spec = CATEGORY_SPECS[sub_type]

    # Sample phrasing variants
    phrasing_variant = {}
    for axis_name, prob in spec.get("phrasing_axes", {}).items():
        if rng.random() < prob:
            if axis_name not in INSTORE_PHRASING_AXES:
                raise InstoreBlueprintSynthesisError(
                    f"Unknown phrasing axis {axis_name!r} in sub_type {sub_type!r}"
                )
            axis = INSTORE_PHRASING_AXES[axis_name]
            phrasing_variant[axis_name] = sample_phrasing(axis, rng)

    # Sample blueprint configuration from spec
    blueprint_data = _sample_blueprint_from_spec(spec, rng)

    # Resolve city (profile → arg → fallback)
    resolved_city = city or profile.get("常住地") or "上海"

    # Anchor shop POI search on the user's real home coordinates (from the
    # shared enriched profile). Falls back to city-center inside the shop
    # generator when coords are absent.
    home_location = _home_location_str(profile)

    # Generate Gaode-anchored shops with LLM-driven product catalogs. The
    # store_product_evidence_binding variant (when sampled) shapes the shop
    # world so the binding constraint is verifiable (nearest target / planted
    # discriminating attribute).
    evidence_variant = phrasing_variant.get("store_product_evidence_binding")
    shop_profiles = _generate_shops(
        spec=spec,
        blueprint_data=blueprint_data,
        rng=rng,
        task_idx=task_idx,
        city=resolved_city,
        gaode=gaode,
        llm=llm,
        home_location=home_location,
        evidence_variant=evidence_variant,
    )

    return {
        "task_id": f"SYN_INSTORE_{task_idx:04d}",
        "category": spec["skeleton"],
        "sub_type": sub_type,
        "spec_summary": spec,
        "phrasing_variant": phrasing_variant,
        "blueprint_data": blueprint_data,
        "shop_profiles": shop_profiles,
        "profile": profile,
    }


def _sample_blueprint_from_spec(spec: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Sample blueprint configuration from CATEGORY_SPECS.

    Args:
        spec: The sub_type specification from CATEGORY_SPECS
        rng: Random number generator

    Returns:
        Blueprint data with sampled:
            - shop_category ("到综" or "到餐")
            - reservation_mode ("book" or "reservation")
            - product_count
            - rubric_count
            - special fields (multi_shop_compare, history_reference, cancel_count, etc.)
    """
    # Sample shop category
    shop_weights = spec["shop_category_weights"]
    shop_category = rng.choices(
        list(shop_weights.keys()),
        weights=list(shop_weights.values())
    )[0]

    # Sample reservation mode (mutually exclusive)
    reservation_weights = spec["reservation_mode_weights"]
    reservation_mode = rng.choices(
        list(reservation_weights.keys()),
        weights=list(reservation_weights.values())
    )[0]

    # Sample product count
    product_min, product_max = spec["product_count_range"]
    product_count = rng.randint(product_min, product_max)

    # Sample rubric count
    rubric_min, rubric_max = spec["rubric_range"]
    rubric_count = rng.randint(rubric_min, rubric_max)

    blueprint_data = {
        "shop_category": shop_category,
        "reservation_mode": reservation_mode,
        "enable_reservation": (reservation_mode == "reservation"),
        "enable_book": (reservation_mode == "book"),
        "product_count": product_count,
        "rubric_count": rubric_count,
    }

    # Sub_type specific fields
    if "multi_shop_compare_prob" in spec:
        blueprint_data["multi_shop_compare"] = rng.random() < spec["multi_shop_compare_prob"]

    if "weather_branch_prob" in spec:
        blueprint_data["weather_branch"] = rng.random() < spec["weather_branch_prob"]

    if "time_constraint_prob" in spec:
        blueprint_data["time_constraint"] = rng.random() < spec["time_constraint_prob"]

    if "inventory_constraint_prob" in spec:
        blueprint_data["inventory_constraint"] = rng.random() < spec["inventory_constraint_prob"]

    if "history_order_count_range" in spec:
        hist_min, hist_max = spec["history_order_count_range"]
        blueprint_data["history_order_count"] = rng.randint(hist_min, hist_max)

    if "history_reference_prob" in spec:
        blueprint_data["history_reference"] = rng.random() < spec["history_reference_prob"]

    if "cancel_count_range" in spec:
        cancel_min, cancel_max = spec["cancel_count_range"]
        blueprint_data["cancel_count"] = rng.randint(cancel_min, cancel_max)

    if "cross_shop_cancel_prob" in spec:
        blueprint_data["cross_shop_cancel"] = rng.random() < spec["cross_shop_cancel_prob"]

    if "paid_unpaid_split" in spec:
        blueprint_data["paid_unpaid_split"] = spec["paid_unpaid_split"]

    return blueprint_data


def _home_location_str(profile: dict[str, Any]) -> str | None:
    """Build a Gaode 'lng,lat' anchor string from the enriched profile's 家庭坐标.

    Returns None when coordinates are missing or non-numeric, letting the shop
    generator fall back to its city-center table.
    """
    coord = profile.get("家庭坐标")
    if not isinstance(coord, dict):
        return None
    lng = coord.get("longitude")
    lat = coord.get("latitude")
    try:
        lng_f = float(lng)
        lat_f = float(lat)
    except (TypeError, ValueError):
        return None
    if lng_f == 0.0 and lat_f == 0.0:
        return None
    return f"{lng_f},{lat_f}"


def _generate_shops(
    *,
    spec: dict[str, Any],
    blueprint_data: dict[str, Any],
    rng: random.Random,
    task_idx: int,
    city: str,
    gaode: GaodeClient,
    llm: LLMClient,
    home_location: str | None = None,
    evidence_variant: str | None = None,
) -> list[dict[str, Any]]:
    """Generate Gaode-anchored shop profiles for the task.

    Returns a list of reference-schema shop dicts. The first shop is the
    target; remaining shops are distractions. Total shop count: 4-10
    (matching reference distribution).

    Raises:
        InstoreBlueprintSynthesisError: If Gaode/LLM fails (hard-reject).
    """
    target_product_count = max(1, blueprint_data.get("product_count", 3))

    # Reference distribution: 4-10 shops/task. Bump to upper half when
    # multi_shop_compare is set so the agent has more choices to compare.
    if blueprint_data.get("multi_shop_compare"):
        total_shops = rng.randint(6, 10)
    else:
        total_shops = rng.randint(4, 8)

    shops = generate_shops_for_task(
        task_idx=task_idx,
        shop_category=blueprint_data["shop_category"],
        enable_reservation=blueprint_data["enable_reservation"],
        enable_book=blueprint_data["enable_book"],
        target_product_count=target_product_count,
        city=city,
        rng=rng,
        gaode=gaode,
        llm=llm,
        total_shops=total_shops,
        home_location=home_location,
        evidence_variant=evidence_variant,
    )
    for shop in shops:
        validate_shop_constraints(shop)
    return shops


def build_instore_task_with_phrasing(
    blueprint: dict[str, Any],
    llm_client: Any,
    rng: random.Random,
) -> dict[str, Any]:
    """Build Instore task with phrasing constraints injected into LLM prompt.

    Args:
        blueprint: Blueprint from design_instore_blueprint_with_phrasing
        llm_client: LLM client (any failure raises)
        rng: Random number generator

    Returns:
        Complete task dict with:
            - instructions
            - rubrics
            - required_orders
            - environment
            - metadata (category, sub_type, phrasing_variant)

    Raises:
        InstoreBlueprintSynthesisError: If LLM call fails or validation fails
    """
    phrasing_variant = blueprint["phrasing_variant"]
    blueprint_data = blueprint["blueprint_data"]
    shop_profiles = blueprint["shop_profiles"]

    # Build base prompt
    prompt = _build_base_prompt(blueprint_data, shop_profiles, blueprint["sub_type"])

    # Inject phrasing constraints
    prompt = _inject_phrasing_constraints(prompt, phrasing_variant, blueprint_data)

    # Call LLM (hard-reject on failure)
    system_prompt = "You are a task generation assistant for Instore (到店服务) synthetic data."
    user_payload = {"task_prompt": prompt}

    try:
        llm_response = llm_client.complete_json(system_prompt, user_payload)
    except Exception as e:
        raise InstoreBlueprintSynthesisError(
            f"LLM call failed for task {blueprint['task_id']}: {e}"
        ) from e

    if not isinstance(llm_response, dict):
        raise InstoreBlueprintSynthesisError(
            f"LLM returned non-dict response for task {blueprint['task_id']}"
        )

    # Assemble vita-Task compatible structure (reference instore tasks.json shape)
    profile = blueprint.get("profile") or {}
    task_id = blueprint["task_id"]
    user_id = profile.get("用户id") or f"U{rng.randint(100000, 999999)}"

    llm_environment = llm_response.get("environment", {}) or {}
    if not isinstance(llm_environment, dict):
        llm_environment = {}

    # environment.location is a list of user-side locations (home/work/etc.)
    user_locations = _coerce_location_list(
        llm_environment.get("location"), profile, rng
    )

    # environment.weather is a list of Weather rows
    weather_rows = _coerce_weather_list(llm_environment.get("weather"), profile)

    environment = {
        "time": llm_environment.get("time", ""),
        "user_id": user_id,
        "location": user_locations,
        "weather": weather_rows,
        "shops": {shop["shop_id"]: _clean_shop_for_env(shop) for shop in shop_profiles},
        "orders": _coerce_dict(llm_environment.get("orders")),
        "books": _coerce_dict(llm_environment.get("books")),
        "reservations": _coerce_dict(llm_environment.get("reservations")),
        "user_historical_behaviors": {},
    }

    # Fill structured user_historical_behaviors (到综+到餐 scenarios)
    environment["user_historical_behaviors"] = build_instore_user_historical_behaviors(
        profile, shop_profiles, rng,
    )

    # Translate LLM's required_orders (shop_name + product_name) into
    # vita Order / ReservationInfo dicts that reference shop_id / product_id.
    raw_required = llm_response.get("required_orders") or []
    required_orders, history_orders, history_reservations = _translate_required_orders(
        raw_required,
        shop_profiles,
        environment_time=environment["time"],
        user_id=user_id,
        task_id=task_id,
    )
    # Cancel skeletons emit history records we need to seed into environment so
    # that cancel_<id> tool calls can resolve — orders into environment.orders
    # and reservations into environment.reservations (cancels can target either).
    for ho in history_orders:
        environment["orders"][ho["order_id"]] = ho
    for hr in history_reservations:
        environment["reservations"][hr["reservation_id"]] = hr

    # history_reference sub_types: inject pre-existing orders so agent can
    # search_orders and find "上次那个". Use the first required_order as the
    # historical template (same shop, same product, earlier date, status=consumed).
    bp_data = blueprint.get("blueprint_data") or {}
    if (
        bp_data.get("history_reference")
        and required_orders
        and not history_orders
        and not history_reservations
    ):
        history_count = bp_data.get("history_order_count") or 1
        for hi in range(history_count):
            template = required_orders[0] if required_orders else None
            if not template:
                break
            if "order_id" in template:
                hist_order = dict(template)
                hist_order["order_id"] = f"{task_id}H{hi + 1:03d}"
                hist_order["status"] = "consumed"
                hist_order["create_time"] = "2026-04-01 12:00:00"
                hist_order["update_time"] = "2026-04-01 12:00:00"
                environment["orders"][hist_order["order_id"]] = hist_order
            elif "reservation_id" in template:
                hist_res = dict(template)
                hist_res["reservation_id"] = f"{task_id}H{hi + 1:03d}"
                hist_res["status"] = "consumed"
                hist_res["update_time"] = "2026-04-01 12:00:00"
                hist_res["reservation_time"] = "2026-04-01 14:00:00"
                environment["reservations"][hist_res["reservation_id"]] = hist_res

    rubrics = list(llm_response.get("rubrics") or [])
    evaluation_criteria = _build_evaluation_criteria(required_orders, rubrics)

    user_profile = _build_user_profile(profile, environment, llm_response)

    task = {
        "id": task_id,
        "domain": "instore",
        "environment": environment,
        "user_scenario": {"user_profile": user_profile},
        "instructions": llm_response.get("instructions", ""),
        "evaluation_criteria": evaluation_criteria,
        "message_history": [],
        # Side metadata kept off the wire — strip before injection.
        "_synth_metadata": {
            "category": blueprint["category"],
            "sub_type": blueprint["sub_type"],
            "phrasing_variant": phrasing_variant,
            "blueprint_data": blueprint_data,
        },
    }

    _validate_instore_task(task)

    return task


def _build_base_prompt(
    blueprint_data: dict[str, Any],
    shop_profiles: list[dict],
    sub_type: str,
) -> str:
    """Build base LLM prompt from blueprint data and shop profiles.

    Args:
        blueprint_data: Blueprint configuration
        shop_profiles: Generated shop profiles
        sub_type: Sub_type identifier (drives skeleton-specific rules)

    Returns:
        Base prompt string (without phrasing constraints)
    """
    shop_category = blueprint_data["shop_category"]
    enable_reservation = blueprint_data["enable_reservation"]
    enable_book = blueprint_data["enable_book"]
    rubric_count = blueprint_data["rubric_count"]
    reservation_mode = "reservation" if enable_reservation else "book"

    # Build shop context
    shop_context = []
    for i, shop in enumerate(shop_profiles, 1):
        location = shop.get("location") or {}
        product_lines = []
        for p in shop.get("products", []):
            tag = "[T]" if p.get("product_type") == "target" else "[D]"
            product_lines.append(f"{tag} {p.get('name', '')} (¥{p.get('price', 0)})")
        shop_str = f"""Shop {i} ({shop.get('shop_type', '?')}):
- shop_id: {shop.get('shop_id', '')}
- shop_name: {shop.get('shop_name', '')}
- score: {shop.get('score', '')}
- address: {location.get('address', '')}
- category: {shop.get('category', '')}
- enable_reservation: {shop.get('enable_reservation', False)}
- enable_book: {shop.get('enable_book', False)}
- book_price: {shop.get('book_price', 0)}
- tags: {', '.join(shop.get('tags', []))}
- products: {'; '.join(product_lines)}
"""
        shop_context.append(shop_str)

    if reservation_mode == "reservation":
        mode_rule = (
            "Mode = reservation: every entry in required_orders MUST include "
            "a `reservation_time` (and `customer_count`). Do not produce any "
            "row without `reservation_time`."
        )
        if shop_category == "到综":
            mode_rule += (
                " For 到综 shops, you MAY add an additional row WITHOUT "
                "`reservation_time` to represent the package-purchase ledger "
                "(买券) — but only when the user instruction explicitly mentions "
                "buying a package as well as making the reservation."
            )
    else:  # book
        mode_rule = (
            "Mode = book: every entry in required_orders is a package/order "
            "purchase (买券 / 买餐券 / 买课程). Do NOT include `reservation_time` "
            "or `customer_count` on any row — the shop does not support "
            "reservation in this task."
        )

    skeleton_rules: list[str] = []
    history_count = blueprint_data.get("history_order_count", 0) or 0
    cancel_count = blueprint_data.get("cancel_count", 0) or 0
    paid_unpaid_split = blueprint_data.get("paid_unpaid_split")

    if "cancel" in sub_type:
        n_cancel = max(int(cancel_count), 1)
        skeleton_rules.append(
            "Skeleton = cancel_then_create: the user is cancelling existing "
            "orders/reservations and immediately creating new ones. You MUST:"
        )
        skeleton_rules.append(
            f"  * populate `environment.history_orders` with at least {n_cancel} "
            f"prior records (each must have `order_id`, `shop_name`, "
            f"`product_name`, and a non-cancelled status like `paid`/`unconsumed`)."
        )
        skeleton_rules.append(
            f"  * include {n_cancel} cancel rows in `required_orders` with "
            f"`status=\"cancelled\"` and `order_id` matching one of the entries "
            f"in `environment.history_orders` exactly."
        )
        skeleton_rules.append(
            "  * include the new replacement order(s)/reservation(s) the user "
            "actually wants this turn, separately from the cancel rows."
        )
        skeleton_rules.append(
            "  * The user instruction MUST mention referencing or modifying the "
            "previous booking (e.g. \"上次那个/原来那单\"); evaluator will check this."
        )
    elif "history" in sub_type:
        n_history = max(int(history_count), 1)
        skeleton_rules.append(
            "Skeleton = fresh_with_history: the user already has prior bookings, "
            "but they are NOT being cancelled this turn."
        )
        skeleton_rules.append(
            f"  * populate `environment.history_orders` with {n_history} prior "
            f"records (status `paid`/`unconsumed`)."
        )
        if blueprint_data.get("history_reference"):
            skeleton_rules.append(
                "  * The user instruction MUST reference one of these history "
                "records explicitly (e.g. \"上次的店\" / \"原来那个\")."
            )
        else:
            skeleton_rules.append(
                "  * The user does NOT reference history — the prior records "
                "are distractors only."
            )
    elif "no_pay" in sub_type:
        if paid_unpaid_split == 0.0:
            skeleton_rules.append(
                "Skeleton = create_no_pay (no_pay_all): every ORDER/券 entry in "
                "`required_orders` MUST have `status=\"unpaid\"`. The user only "
                "wants to create/buy券, never to authorise payment. NOTE: a "
                "reservation row (with `reservation_time`) is ALWAYS "
                "`status=\"unconsumed\"` — reservations have no payment state, "
                "so never put `unpaid`/`paid` on a reservation row."
            )
        else:
            skeleton_rules.append(
                "Skeleton = create_no_pay (no_pay_partial): mix `status=\"paid\"` "
                "and `status=\"unpaid\"` ORDER/券 rows in `required_orders`. The "
                "user explicitly authorises payment for SOME items and explicitly "
                "defers payment for OTHERS — the split must be visible in the "
                "instruction wording. NOTE: reservation rows (with "
                "`reservation_time`) are ALWAYS `status=\"unconsumed\"`, never "
                "`unpaid`/`paid`."
            )
    else:
        # fresh_all_paid family — default behaviour: paid where applicable.
        skeleton_rules.append(
            "Skeleton = fresh_all_paid: orders should default to "
            "`status=\"paid\"` (or `status=\"unconsumed\"` for reservations the "
            "user has not yet attended), unless the user phrasing clearly "
            "indicates otherwise."
        )

    skeleton_block = "\n".join(skeleton_rules)

    prompt = f"""Generate an Instore task (到店服务预订) with the following configuration:

Sub_type: {sub_type}
Shop category: {shop_category}
Reservation mode: {reservation_mode}
Minimum rubrics: {rubric_count} (produce 8–15 total when possible)

Available shops (one is the TARGET shop the user actually wants; the rest are
distractions whose products/capabilities should NOT be selected):
{chr(10).join(shop_context)}

The task should be a natural user request for in-store service booking that
points (implicitly or explicitly) at the TARGET shop's TARGET products. Do NOT
select distraction shops or distraction products in `required_orders`.

=== COMPLEXITY REQUIREMENTS ===
1. `instructions` MUST be 200–350 Chinese characters describing a MULTI-STEP
   scenario. The user should have at least 2 distinct consumption goals (e.g.,
   "做完SPA后还想去附近吃饭", "健身完想买杯咖啡"). Each goal maps to a
   separate required_order entry.
2. Include at least ONE conditional or preference-based reasoning element:
   - Weather-dependent choice: "如果不下雨就去户外/室外..."
   - Distance/rating constraint: "离家3公里内，评分4.5以上"
   - Time-based condition: "如果周六有空就约周六，没空就周日"
   - History reference (for history sub_types): "上次那家/之前买的那个"
2a. 反泄露铁律（最重要，2026-06-08）：agent 在 eval 时只看得到 `instructions`，看不到
   rubric / required_orders。凡是需要 agent **推算/推断/比较** 才能得到的值，instructions 里
   **只能给原始线索，绝不能写出算好的结论**：
   - 相对时间（17点出发+开车1小时）→ ❌不要写"预约18点"，✅只给"5点出发开车1小时到店"，让 agent 自己加；
   - 人数推断（4成人+1只拍照不玩）→ ❌不要写"点四人餐"，✅只给"我们5个但1人只拍照不吃"，让 agent 推参与人数；
   - 买券 vs 买券+预约 → ❌不要写"买券并预约"/"只买券不用预约"，✅用服务类目自然带出，让 agent 判该不该约；
   - 改预约保留人数 → ❌不要补"人数不变还是2人"（这等于把要保留的值告诉 agent），✅只说"把预约改到3点"。
   一句话：instruction 给"题面"，不给"答案"；算好的时间/人数/份数只许出现在 rubric / required_orders。
3. `required_orders` MUST have 2–4 entries (matching the multi-step goals).
   Each must reference a TARGET shop + TARGET product.
4. `rubrics` MUST have 8–15 entries covering:
   - Shop selection criteria (距离/评分/类型/连锁/标签)
   - Product choice criteria (套餐内容/价格/禁忌)
   - Reservation/booking details (时间/人数/日期)
   - Overall constraints (总花费/天气条件/距离限制)
4a. 状态断言规则（重要）：rubric 涉及订单状态时，
   - **预约（reservation）只有 `unconsumed` / `cancelled` 两种状态**——绝不要写"预约状态应为
     paid/unpaid/已支付/未支付"，那是不可能达成的（vita 预约没有支付态），会让该 rubric 永远判 false。
   - 只有"买券/套餐订单（order）"才谈 `unpaid`/`paid`。买券+预约双账本场景，支付断言只针对券订单。
4b. rubric 严格度：不要把每条 rubric 都写成"必须/MUST"。只有真正的硬约束（取消哪单、选哪家店、
   推算出的时间/人数/数量）才用"必须"；偏好类（座位/口味/氛围）写成可选或加权描述，避免一个软偏好
   未落地就把整题判 0。参考官方 instore：硬性"必须"类约占 15%，其余为可分级描述。

=== IMPORTANT INSTORE RULES ===
- {mode_rule}
- Every required_order row MUST reference the target shop by `shop_name` and
  the chosen target product by `product_name` exactly as listed above.
- environment.time MUST be a future timestamp (year >= 2026); reservation_time
  MUST be strictly after environment.time.
- If inventory_constraint is set, respect product quantity limits.
- Party size must match reservation customer_count.

Skeleton-specific rules:
{skeleton_block}

Output format (JSON). Do NOT include `environment.shops`, `environment.location`
or `environment.user_profile` — the harness wires the canonical shop list, the
user's real home location, and the user profile in afterwards. Emit the rest of
the vita instore Task schema below.
{{
    "instructions": "Agent-facing instructions in Chinese (what the user wants)",
    "rubrics": ["rubric 1", "rubric 2", ...],   // overall_rubrics for evaluator
    "required_orders": [
        {{
            "shop_name": "...",          // must match a TARGET shop's shop_name
            "product_name": "...",       // must match one of that shop's TARGET products
            "quantity": 1,
            // STATUS is entity-specific:
            //   reservation row (has reservation_time) → ONLY "unconsumed" or "cancelled"
            //   order/券 row (no reservation_time)      → ONLY "unpaid", "paid" or "cancelled"
            // Never put paid/unpaid on a reservation; never put unconsumed on an order.
            "status": "unconsumed (reservations) | unpaid|paid (orders) | cancelled",
            "reservation_time": "YYYY-MM-DD HH:MM:SS" (if reservation row),
            "customer_count": N (if reservation),
            "order_id": "..." (REQUIRED when status==cancelled; will be seeded into env.orders)
        }}
    ],
    "environment": {{
        "time": "YYYY-MM-DD HH:MM:SS",
        "weather": [
            {{"city": "<the user's 常住地>", "category": "晴", "datetime": "YYYY-MM-DD",
              "temperature": [10, 22], "humidity": 55}}
        ]
    }}
}}
"""
    return prompt


def _inject_phrasing_constraints(
    prompt: str,
    phrasing_variant: dict[str, str],
    blueprint_data: dict[str, Any],
) -> str:
    """Inject phrasing constraints into LLM prompt.

    Args:
        prompt: Base prompt
        phrasing_variant: Sampled phrasing variants
        blueprint_data: Blueprint configuration

    Returns:
        Prompt with phrasing constraints appended
    """
    if not phrasing_variant:
        return prompt

    constraints = ["\n\nPhrasing constraints (how user expresses intent):"]

    # P0: Purchase + Reservation ledger expression
    if "purchase_reservation_ledger_expression" in phrasing_variant:
        variant = phrasing_variant["purchase_reservation_ledger_expression"]
        if variant == "explicit_both":
            constraints.append("- User will explicitly say '买[套餐]并预约[时间]' (buy + book, both actions)")
        elif variant == "buy_then_book":
            constraints.append("- User will say '先买券，再约时间' (buy first, then book separately)")
        elif variant == "package_implicit":
            constraints.append("- User will say '[服务]套餐，[时间]' (implicit: need to infer buy券+预约)")
        elif variant == "service_category":
            constraints.append("- User will say '[到综服务]券，约[时间]' (到综 service = buy券+预约)")

    # P0: Reservation modify expression
    if "reservation_modify_expression" in phrasing_variant:
        variant = phrasing_variant["reservation_modify_expression"]
        if variant == "time_only":
            constraints.append("- User will say '把预约改到[新时间]' (change time only, preserve party size)")
        elif variant == "date_only":
            constraints.append("- User will say '改到[日期]' (change date, preserve time+party size)")
        elif variant == "explicit_preserve":
            constraints.append("- User will say '改时间，人数不变' (explicit: time changes, party size preserved)")
        elif variant == "add_person":
            constraints.append("- User will say '改到[时间]，再加一个人' (time + party size both change)")

    # P1: Time reasoning expression
    if "time_reasoning_expression" in phrasing_variant:
        variant = phrasing_variant["time_reasoning_expression"]
        if variant == "duration_exact":
            constraints.append("- User will say '[时间A]下班，[N]小时到店' (A + N hours = exact arrival, no buffer)")
        elif variant == "arrival_then_duration":
            constraints.append("- User will say '[时间A]出发，开车[N]小时' (A + N = exact arrival)")
        elif variant == "priority_with_fallback":
            constraints.append("- User will say '优先[时间A]，不行就[时间B]' (check availability, choose available)")
        elif variant == "operating_hours_gate":
            constraints.append("- User will request time before operating hours starts (must check and adjust)")

    # P1: Party size expression
    if "party_size_expression" in phrasing_variant:
        variant = phrasing_variant["party_size_expression"]
        if variant == "explicit_split":
            constraints.append("- User will say '[N]成人、[M]幼儿、[K]婴儿' (buy for N+M or N+M+K depending on policy)")
        elif variant == "non_participant":
            constraints.append("- User will say '[某人]不参与只拍照' (party size ≠ service count)")
        elif variant == "avoid_stranger_capacity":
            constraints.append("- User will say '[N]人不想拼课' (need to buy full capacity class, e.g., N=6 → buy 8-person class)")
        elif variant == "implicit_count":
            constraints.append("- User will say '我们几个朋友' (need to infer exact party size from context)")

    # Payment intent expression (used in cancel/no_pay scenarios)
    if "payment_intent_expression" in phrasing_variant:
        variant = phrasing_variant.get("payment_intent_expression", "")
        # This axis may not have explicit variants in INSTORE_PHRASING_AXES
        # Just note that payment intent should be clear from phrasing
        constraints.append("- Payment intent should be clear from user's phrasing (直接支付 vs 先订好 vs 仅查看)")

    # Store/product evidence binding (bad-case 第5类): the constraint must be
    # answerable from shop tags/name/score/location and bound to a real
    # shop_id/product_id; distraction shops are near-misses, not random.
    if "store_product_evidence_binding" in phrasing_variant:
        variant = phrasing_variant["store_product_evidence_binding"]
        if variant == "nearest":
            constraints.append("- User will say '最近的那家' — the target shop is the one geographically closest to the user's home; do NOT pick a farther same-category shop")
        elif variant == "attribute_filter":
            constraints.append("- User will require a discriminating attribute (开业年限/停车场/营业到凌晨/包间/全自助/设施新) — the target shop's tags satisfy it; distraction shops violate it by one attribute. Bind the requirement to the shop whose tags actually match")
        elif variant == "same_store_multi":
            constraints.append("- User will want MULTIPLE items (菜品套餐+饮品套餐 / 服务+附加项) from the SAME shop — every required_order MUST reference the same target shop_name; do NOT split across shops")
        elif variant == "history_product_recall":
            constraints.append("- User will reference a past order ('上次那家…的[商品]') — bind it to the historical shop+product and place the order at that exact shop_id/product_id, not a similar one")

    if len(constraints) > 1:
        return prompt + "\n".join(constraints)
    else:
        return prompt


def _validate_instore_task(task: dict[str, Any]) -> None:
    """Validate generated Instore task against the reference vita-Task schema.

    Checks:
        1. Top-level required fields present (id/domain/instructions/
           environment/user_scenario/evaluation_criteria/message_history)
        2. Instructions non-empty
        3. environment.shops is a non-empty dict keyed by shop_id
        4. evaluation_criteria.expected_states[0].required_orders non-empty
           and every row references a real shop_id (and product_id when applicable)
        5. overall_rubrics count matches blueprint
        6. 到综 + dual-ledger phrasing → both an instore-order row and a
           reservation row are present
    """
    required_fields = [
        "id", "domain", "instructions", "environment",
        "user_scenario", "evaluation_criteria", "message_history",
    ]
    for field in required_fields:
        if field not in task:
            raise InstoreBlueprintSynthesisError(f"Task missing required field: {field}")

    if not task["instructions"].strip():
        raise InstoreBlueprintSynthesisError("Task instructions are empty")

    environment = task.get("environment") or {}
    shops = environment.get("shops")
    if not isinstance(shops, dict) or not shops:
        raise InstoreBlueprintSynthesisError(
            "environment.shops must be a non-empty dict keyed by shop_id"
        )

    ec = task.get("evaluation_criteria") or {}
    states = ec.get("expected_states") or []
    if not states or not isinstance(states, list):
        raise InstoreBlueprintSynthesisError("expected_states must be a non-empty list")
    required_orders = states[0].get("required_orders") or []
    if not required_orders:
        raise InstoreBlueprintSynthesisError("expected_states[0].required_orders is empty")

    # Index shop_id and (shop_id, product_id) for cross-referencing. Also track
    # which shops are targets and which (shop_id, product_id) are target products
    # so we can reject required_orders that point at distraction shops/products
    # (the prompt forbids it, but the LLM does it ~32% of the time and only the
    # qty=0 subset surfaced via inventory closure — the rest silently produced a
    # gold answer that buys a decoy).
    valid_shop_ids: set[str] = set()
    valid_product_ids: set[tuple[str, str]] = set()
    target_shop_ids: set[str] = set()
    target_product_ids: set[tuple[str, str]] = set()
    for shop in shops.values():
        if not isinstance(shop, dict):
            continue
        sid = shop.get("shop_id") or ""
        if sid:
            valid_shop_ids.add(sid)
            if shop.get("shop_type") == "target":
                target_shop_ids.add(sid)
        for product in shop.get("products", []) or []:
            if isinstance(product, dict):
                pid = product.get("product_id") or ""
                if pid:
                    valid_product_ids.add((sid, pid))
                    if product.get("product_type") == "target":
                        target_product_ids.add((sid, pid))

    for row in required_orders:
        if not isinstance(row, dict):
            raise InstoreBlueprintSynthesisError(
                f"required_order must be a dict, got {type(row).__name__}"
            )
        # Status legality by entity type: vita tools can only ever produce
        # {unconsumed, cancelled} for a reservation and {unpaid, paid, cancelled}
        # for an order. A gold row with an unachievable status makes any rubric
        # asserting it impossible to satisfy. _translate_required_orders clamps
        # this, so a violation here means an upstream regression — hard-reject.
        _is_res = ("reservation_id" in row) or ("reservation_time" in row)
        _st = row.get("status")
        if _is_res and _st not in {"unconsumed", "cancelled"}:
            raise InstoreBlueprintSynthesisError(
                f"reservation row has illegal status {_st!r}; "
                "reservations can only be unconsumed or cancelled"
            )
        if not _is_res and _st not in {"unpaid", "paid", "cancelled"}:
            raise InstoreBlueprintSynthesisError(
                f"order row has illegal status {_st!r}; "
                "orders can only be unpaid, paid or cancelled"
            )
        # Cancel rows reference environment.orders by order_id; their store_id
        # must still resolve to a real shop in the live shops dict.
        sid = row.get("store_id") or row.get("shop_id") or ""
        if row.get("status") == "cancelled":
            if sid and sid not in valid_shop_ids:
                raise InstoreBlueprintSynthesisError(
                    f"cancelled order references unknown shop_id {sid!r}"
                )
            continue
        if sid not in valid_shop_ids:
            raise InstoreBlueprintSynthesisError(
                f"required_order references shop_id {sid!r} not in environment.shops"
            )
        # The fulfilled order must land on the TARGET shop, not a distraction.
        if sid not in target_shop_ids:
            raise InstoreBlueprintSynthesisError(
                f"required_order references distraction shop_id {sid!r}; "
                "only the target shop may be fulfilled"
            )
        # instore Order rows carry products[]; reservation rows carry reservation_id
        if "reservation_id" in row:
            continue
        product_lines = row.get("products") or []
        if not product_lines:
            raise InstoreBlueprintSynthesisError(
                f"required_order at shop {sid!r} has no product lines"
            )
        for p in product_lines:
            if isinstance(p, dict):
                pid = p.get("product_id") or ""
                # An empty product_id means the LLM's product_name did not match
                # any catalog product (_find_product returned None), leaving a
                # phantom line with product_id="" and total_price=0 that would
                # silently pass. Reject it instead of shipping a broken gold order.
                if not pid:
                    raise InstoreBlueprintSynthesisError(
                        f"required_order at shop {sid!r} has an unresolved product "
                        f"(product_name did not match any catalog product)"
                    )
                if (sid, pid) not in valid_product_ids:
                    raise InstoreBlueprintSynthesisError(
                        f"required_order product_id {pid!r} not in shop {sid!r}"
                    )
                # Reject decoys: a fulfilled product must be a target product.
                if (sid, pid) not in target_product_ids:
                    raise InstoreBlueprintSynthesisError(
                        f"required_order references distraction product_id {pid!r} "
                        f"in shop {sid!r}; only target products may be fulfilled"
                    )

    # Rubric count check: production prompt asks for richer rubrics than the
    # blueprint minimum; accept >= expected_rubric_count.
    metadata = task.get("_synth_metadata") or {}
    blueprint_data = metadata.get("blueprint_data") or {}
    expected_rubric_count = blueprint_data.get("rubric_count")
    overall_rubrics = ec.get("overall_rubrics") or []
    if expected_rubric_count and len(overall_rubrics) < expected_rubric_count:
        raise InstoreBlueprintSynthesisError(
            f"overall_rubrics count {len(overall_rubrics)} < expected minimum {expected_rubric_count}"
        )

    # 到综 + dual-ledger phrasing constraint
    sub_type = metadata.get("sub_type", "")
    phrasing_variant = metadata.get("phrasing_variant") or {}
    dual_ledger_required = (
        blueprint_data.get("shop_category") == "到综"
        and blueprint_data.get("enable_reservation")
        and "purchase_reservation_ledger_expression" in phrasing_variant
    )
    if dual_ledger_required:
        non_cancel = [r for r in required_orders if r.get("status") != "cancelled"]
        has_order = any("reservation_id" not in r for r in non_cancel)
        has_reservation = any("reservation_id" in r for r in non_cancel)
        if not (has_order and has_reservation):
            raise InstoreBlueprintSynthesisError(
                f"到综 with purchase_reservation_ledger phrasing (sub_type={sub_type}) "
                f"must have BOTH instore-order row and reservation row"
            )

    # store_product_evidence_binding constraints — make the binding verifiable.
    evidence_variant = phrasing_variant.get("store_product_evidence_binding")
    if evidence_variant:
        non_cancel = [r for r in required_orders if r.get("status") != "cancelled"]
        non_cancel_sids = {_row_store_id(r) for r in non_cancel if _row_store_id(r)}

        if evidence_variant == "same_store_multi":
            # All fulfilled rows must land on one shop, and there must be >1 row.
            if len(non_cancel) < 2 or len(non_cancel_sids) != 1:
                raise InstoreBlueprintSynthesisError(
                    f"same_store_multi evidence requires ≥2 required_orders all on the "
                    f"same shop; got {len(non_cancel)} rows across shops {non_cancel_sids}"
                )

        if evidence_variant == "nearest":
            # The fulfilled shop must be the one closest to the user's home coords,
            # otherwise '最近的那家' is not a checkable constraint.
            home = _home_coords_from_env(environment)
            if home is not None and non_cancel_sids:
                nearest_sid = _nearest_shop_id(shops, home)
                if nearest_sid and not non_cancel_sids.issubset({nearest_sid}):
                    raise InstoreBlueprintSynthesisError(
                        f"nearest evidence: required_orders use shops {non_cancel_sids} "
                        f"but the closest shop to home is {nearest_sid!r}"
                    )


# ===== vita-Task schema helpers =====


def _row_store_id(row: dict[str, Any]) -> str:
    """shop_id of a required_order row (Order uses store_id, Reservation shop_id)."""
    return row.get("store_id") or row.get("shop_id") or ""


def _home_coords_from_env(environment: dict[str, Any]) -> tuple[float, float] | None:
    """Pull the user's home (lng, lat) from environment.location[0], or None."""
    locs = environment.get("location") or []
    if not isinstance(locs, list) or not locs or not isinstance(locs[0], dict):
        return None
    try:
        lng = float(locs[0].get("longitude"))
        lat = float(locs[0].get("latitude"))
    except (TypeError, ValueError):
        return None
    if lng == 0.0 and lat == 0.0:
        return None
    return (lng, lat)


def _nearest_shop_id(
    shops: dict[str, Any], home: tuple[float, float]
) -> str | None:
    """shop_id of the shop whose location is closest (haversine) to home."""
    from .shop_generator import _haversine_m

    best_sid, best_d = None, float("inf")
    for sid, shop in shops.items():
        if not isinstance(shop, dict):
            continue
        loc = shop.get("location") or {}
        try:
            lng = float(loc.get("longitude"))
            lat = float(loc.get("latitude"))
        except (TypeError, ValueError):
            continue
        d = _haversine_m(home, (lng, lat))
        if d < best_d:
            best_sid, best_d = sid, d
    return best_sid


def _build_evaluation_criteria(
    required_orders: list[dict[str, Any]],
    rubrics: list[str],
) -> dict[str, Any]:
    """Split rubrics into multi-state evaluation criteria (progressive evaluation).

    Benchmark pattern: same required_orders in every state, different
    state_rubrics per state verifying different dimensions.
    Groups:
      1. Shop selection (商家/店铺/连锁/评分/距离/类型/标签/品类)
      2. Reservation/time (预约/时间/日期/人数/时段)
      3. Product/constraints (套餐/商品/价格/不能/禁忌/包含/不含)
      4. Overall constraints (总花费/总价/不超过/天气/条件)
    """
    SHOP_KEYWORDS = ("商家", "店铺", "连锁", "评分", "距离", "类型", "标签",
                     "品类", "星", "分以上", "km", "公里", "附近", "范围")
    TIME_KEYWORDS = ("预约", "时间", "日期", "人数", "时段", "上午", "下午",
                     "点", "周", "月", "预订")
    PRODUCT_KEYWORDS = ("套餐", "商品", "价格", "不能", "禁忌", "包含", "不含",
                        "产品", "课程", "体验", "服务", "下单")
    OVERALL_KEYWORDS = ("总花费", "总价", "不超过", "天气", "条件", "如果",
                        "温度", "下雨")

    def _classify(rubric: str) -> int:
        r = rubric.lower()
        if any(k in r for k in OVERALL_KEYWORDS):
            return 3
        if any(k in r for k in TIME_KEYWORDS):
            return 1
        if any(k in r for k in PRODUCT_KEYWORDS):
            return 2
        if any(k in r for k in SHOP_KEYWORDS):
            return 0
        return 2  # default to product/constraints group

    groups: dict[int, list[str]] = {0: [], 1: [], 2: [], 3: []}
    for r in rubrics:
        groups[_classify(r)].append(r)

    # Build states from non-empty groups (at least 2 states)
    states = []
    for gid in sorted(groups.keys()):
        if groups[gid]:
            states.append({
                "required_orders": required_orders,
                "optional_orders": [],
                "state_rubrics": groups[gid],
            })

    # Fallback: if splitting produced < 2 states, just use 1 state with all rubrics
    if len(states) < 2:
        states = [{
            "required_orders": required_orders,
            "optional_orders": [],
            "state_rubrics": rubrics,
        }]

    return {
        "expected_states": states,
        "overall_rubrics": rubrics,
    }


def _normalise_dt(value: Any) -> str:
    """Pad HH:MM into HH:MM:SS so reference vita's strptime accepts it."""
    if not value:
        return ""
    s = str(value).strip()
    if s.count(":") >= 2:
        return s
    if " " in s and s.count(":") == 1:
        return s + ":00"
    return s


def _clean_shop_for_env(shop: dict[str, Any]) -> dict[str, Any]:
    """Strip synthesis-internal fields from shop before writing to environment.

    Official benchmark shops.products have 7 fields (no distraction_reason).
    """
    cleaned = dict(shop)
    if "products" in cleaned:
        cleaned["products"] = [
            {k: v for k, v in p.items() if k != "distraction_reason"}
            for p in cleaned["products"]
        ]
    return cleaned


def _coerce_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _coerce_location_list(
    value: Any,
    profile: dict[str, Any],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Build environment.location from the enriched profile's real home anchor.

    The enriched profile carries a real Gaode home address + coordinates, and
    the task's shops are anchored on those same coordinates. The user's home
    location must therefore come from the profile, NOT from the task-synthesis
    LLM (which hallucinates a different city and breaks self-consistency). The
    LLM-emitted ``value`` is intentionally ignored for the home row.
    """
    city = profile.get("常住地") or "上海"
    home_addr = profile.get("家庭住址") or profile.get("家庭地址")
    coord = profile.get("家庭坐标") if isinstance(profile.get("家庭坐标"), dict) else {}
    try:
        lng = float(coord.get("longitude") or 0.0)
        lat = float(coord.get("latitude") or 0.0)
    except (TypeError, ValueError):
        lng = lat = 0.0
    if home_addr:
        return [{"address": str(home_addr), "longitude": lng, "latitude": lat}]
    return [{
        "address": f"{city}用户家庭地址{rng.randint(100, 999)}号",
        "longitude": lng,
        "latitude": lat,
    }]


def _coerce_weather_list(value: Any, profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalise environment.weather to a list[Weather].

    The weather city is forced to the profile's 常住地 (authoritative) so it can
    never drift from the user's real home city / the shop world.
    """
    home_city = profile.get("常住地") or "上海"
    rows: list[dict[str, Any]] = []
    if isinstance(value, list):
        for v in value:
            if not isinstance(v, dict):
                continue
            temp = v.get("temperature")
            if isinstance(temp, list) and len(temp) >= 2:
                temp_pair = [float(temp[0]), float(temp[1])]
            elif isinstance(temp, (int, float)):
                temp_pair = [float(temp), float(temp)]
            else:
                temp_pair = [10.0, 20.0]
            rows.append({
                "city": home_city,
                "category": str(v.get("category") or "晴"),
                "datetime": str(v.get("datetime") or ""),
                "temperature": temp_pair,
                "humidity": float(v.get("humidity") or 50),
            })
    return rows


def _translate_required_orders(
    raw_required: list[dict[str, Any]],
    shop_profiles: list[dict[str, Any]],
    *,
    environment_time: str,
    user_id: str,
    task_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Translate LLM (shop_name, product_name) rows → vita Order/Reservation rows.

    Returns:
        (required_orders, history_orders, history_reservations): rows for
        evaluation_criteria, plus synthetic pre-existing records (for cancel
        skeletons) seeded back into environment.orders / environment.reservations
        so that cancel_<id> tool calls resolve. A cancelled Order row seeds a
        history order; a cancelled Reservation row seeds a history reservation —
        both are needed because instore cancels can target either ledger.
    """
    # Index shop_name -> shop dict and (shop_name, product_name) -> product
    name_to_shop: dict[str, dict[str, Any]] = {}
    for shop in shop_profiles:
        sname = shop.get("shop_name") or ""
        if sname:
            name_to_shop[sname] = shop

    def _find_product(shop: dict[str, Any], product_name: str) -> dict[str, Any] | None:
        # The base prompt lists products as "[T] name" / "[D] name" (target /
        # distraction tag). The LLM frequently echoes that tag back in
        # product_name, so strip a leading "[T] " / "[D] " before matching;
        # otherwise a real target product fails the exact-match and the line
        # ends up with product_id="" (a phantom order).
        wanted = product_name.strip()
        if wanted[:3] in ("[T]", "[D]"):
            wanted = wanted[3:].strip()
        for p in shop.get("products") or []:
            if isinstance(p, dict) and (p.get("name") or "").strip() == wanted:
                return p
        return None

    create_time_default = environment_time or "2026-05-01 10:00:00"

    out_required: list[dict[str, Any]] = []
    out_history: list[dict[str, Any]] = []
    out_history_reservations: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_required, start=1):
        if not isinstance(row, dict):
            continue
        shop_name = row.get("shop_name") or ""
        product_name = row.get("product_name") or ""
        shop = name_to_shop.get(shop_name)
        if shop is None:
            # Unknown shop in cancel rows → still surface a placeholder so
            # validation can warn; non-cancel rows propagate the failure
            continue

        shop_id = shop.get("shop_id") or ""
        product = _find_product(shop, product_name)
        product_id = (product or {}).get("product_id") or ""
        # Use the catalog's canonical product name (the LLM's product_name may
        # carry a "[T] "/"[D] " tag echoed from the prompt listing).
        resolved_name = (product or {}).get("name") or product_name
        unit_price = int((product or {}).get("price") or 0)
        quantity = int(row.get("quantity") or 1)
        raw_status = row.get("status") or ""

        if "reservation_time" in row:
            # Reservation row → vita ReservationInfo dict.
            # Reservations can ONLY be unconsumed or cancelled — the vita tools
            # have no payment path for reservations (instore_reservation always
            # creates status=unconsumed, tools.py; only cancel changes it). An
            # LLM-supplied paid/unpaid is illegal and makes any rubric asserting
            # it impossible to satisfy, so clamp it here.
            status = raw_status if raw_status in {"unconsumed", "cancelled"} else "unconsumed"
            reservation_id = row.get("reservation_id") or f"{task_id}T{idx:03d}"
            reservation = {
                "reservation_id": reservation_id,
                "shop_id": shop_id,
                "reservation_time": _normalise_dt(row.get("reservation_time")),
                "update_time": _normalise_dt(create_time_default),
                "customer_id": user_id,
                "customer_count": int(row.get("customer_count") or 1),
                "status": status,
            }
            out_required.append(reservation)

            # Cancel rows need a matching pre-existing reservation in
            # environment.reservations so the cancel tool call resolves —
            # the Order-only seeding below misses this ledger and was the
            # cause of cancel_multi state_closure failures. The seeded prior
            # reservation must be unconsumed (the only pre-cancel state a
            # reservation can hold), not paid.
            if status == "cancelled":
                history_res = dict(reservation)
                history_res["status"] = "unconsumed"
                out_history_reservations.append(history_res)
        else:
            # Order row → vita Order dict. Orders go unpaid → paid → (cancelled);
            # unconsumed/consumed are not reachable for an order, so clamp.
            status = raw_status if raw_status in {"unpaid", "paid", "cancelled"} else "paid"
            order_id = row.get("order_id") or f"{task_id}T{idx:03d}"
            order = {
                "order_id": order_id,
                "order_type": "instore",
                "user_id": user_id,
                "store_id": shop_id,
                "note": row.get("note") or "",
                "location": None,
                "dispatch_time": "",
                "shipping_time": None,
                "delivery_time": "",
                "total_price": unit_price * quantity,
                "create_time": _normalise_dt(create_time_default),
                "update_time": _normalise_dt(create_time_default),
                "status": status,
                "products": [{
                    "product_id": product_id,
                    "name": resolved_name,
                    "price": unit_price,
                    "quantity": quantity,
                }],
            }
            out_required.append(order)

            # Cancel rows need a matching pre-existing order in
            # environment.orders so the cancel tool call resolves.
            if status == "cancelled":
                history = dict(order)
                history["status"] = "paid"
                out_history.append(history)
    return out_required, out_history, out_history_reservations


def _build_user_profile(
    profile: dict[str, Any],
    environment: dict[str, Any],
    llm_response: dict[str, Any],
) -> dict[str, Any]:
    """Build user_scenario.user_profile (CN keys, mirrors reference benchmark 10 fields).

    The enriched profile (shared Gaode+LLM pipeline) is the single source of
    truth: shops are anchored on its real 家庭坐标, so the user's identity/home
    must match that world. We do NOT let the task-synthesis LLM override these
    fields — doing so reintroduces self-contradictory tasks (e.g. user says
    上海 while every shop sits in 洛阳).
    """
    user_id = environment.get("user_id") or profile.get("用户id") or ""

    # Enriched profile uses 家庭住址/工作地址; the official user_profile schema
    # uses 家庭地址/工作地址. Map across explicitly.
    return {
        "用户id": user_id,
        "职业": profile.get("职业") or "上班族",
        "性别": profile.get("性别") or "未知",
        "年龄段": profile.get("年龄段") or "25~35",
        "常住地": profile.get("常住地") or "上海",
        "家庭地址": profile.get("家庭住址") or profile.get("家庭地址") or "",
        "工作地址": profile.get("工作地址") or "",
        "饮食禁忌": profile.get("饮食禁忌") or "无特殊禁忌",
        "家庭情况": profile.get("家庭情况") or "未知",
        "性格": profile.get("性格") or "未知",
    }


def build_instore_user_historical_behaviors(
    profile: dict[str, Any],
    shop_profiles: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    """Build structured user_historical_behaviors matching benchmark format.

    Generates identity keys + 到综场景 + 到餐场景 based on profile and
    the Gaode-anchored shop_profiles already generated for this task.
    """
    user_id = profile.get("用户id") or ""

    # --- Identity keys (7 fields, always present) ---
    history: dict[str, Any] = {
        "用户id": user_id,
        "职业": profile.get("职业") or "上班族",
        "性别": profile.get("性别") or "未知",
        "年龄段": profile.get("年龄段") or "25~35",
        "常住地": profile.get("常住地") or "上海",
        "家庭地址": profile.get("家庭住址") or profile.get("家庭地址") or "",
        "工作地址": profile.get("工作地址") or "",
    }

    # --- 到综场景 (general lifestyle/commerce) ---
    history["到综场景"] = _build_daozong_scenario(profile, shop_profiles, rng)

    # --- 到餐场景 (dining) ---
    history["到餐场景"] = _build_daocan_scenario(profile, rng)

    return history


def _build_daozong_scenario(
    profile: dict[str, Any],
    shop_profiles: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, Any]:
    """Build 到综场景 section from shop_profiles and profile."""
    # Instore categories for 到综 (non-dining)
    DAOZONG_CATEGORIES = [
        "运动健身/球类运动", "运动健身/游泳", "运动健身/健身房",
        "休闲娱乐/按摩/足疗", "休闲娱乐/KTV", "休闲娱乐/电影院",
        "丽人/美发", "丽人/美甲", "丽人/SPA美容",
        "亲子/亲子游乐", "亲子/早教", "教育/舞蹈培训",
        "宠物/宠物美容", "宠物/宠物医院",
        "医疗/口腔", "医疗/体检",
    ]
    SEARCH_QUERIES = [
        "附近健身房", "按摩推拿", "亲子活动", "周末去哪玩",
        "美发造型", "游泳馆", "足疗养生", "宠物洗澡",
        "瑜伽课", "羽毛球馆", "密室逃脱", "SPA体验",
    ]

    # Sample 3-5 consumed categories with percentage distribution
    n_cats = rng.randint(3, 5)
    cats = rng.sample(DAOZONG_CATEGORIES, k=min(n_cats, len(DAOZONG_CATEGORIES)))
    weights = [rng.randint(10, 50) for _ in cats]
    total_w = sum(weights)
    cat_dist = {c: f"{round(w / total_w * 100)}%" for c, w in zip(cats, weights)}

    # Price ranges per category
    price_ranges = {}
    for c in cats:
        low = rng.choice([30, 50, 60, 80, 100, 120])
        high = low + rng.choice([40, 60, 80, 100, 150, 200])
        price_ranges[c] = f"{low}~{high}元"

    # Rating and time preferences
    rating_low = round(rng.uniform(3.8, 4.3), 1)
    rating_high = round(rating_low + rng.uniform(0.3, 0.7), 1)
    time_start = rng.choice([9, 10, 14, 17, 18, 19])
    time_end = time_start + rng.randint(2, 4)

    # Distance preference
    max_dist = rng.choice([2000, 3000, 5000, 8000])

    # Recent orders from shop_profiles (sample from generated shops)
    recent_orders = []
    shops_with_products = [s for s in shop_profiles if s.get("products")]
    for shop in rng.sample(shops_with_products, k=min(3, len(shops_with_products))):
        products = shop.get("products", [])
        if products:
            prod = rng.choice(products)
            recent_orders.append({"店铺": shop["shop_name"], "商品": prod["name"]})

    # Search history
    searches = rng.sample(SEARCH_QUERIES, k=rng.randint(3, 5))

    return {
        "常消费门店类目": cat_dist,
        "各品类消费价格区间": price_ranges,
        "商户星级区间": f"{rating_low}~{rating_high}星",
        "最常消费时间段": f"{time_start}~{time_end}点",
        "消费距离偏好": f"0~{max_dist}m",
        "近期订单": recent_orders,
        "搜索记录": searches,
    }


def _build_daocan_scenario(
    profile: dict[str, Any],
    rng: random.Random,
) -> dict[str, Any]:
    """Build 到餐场景 section with 3 dining sub-categories."""
    DINING_SECTIONS = [
        ("品质就餐", [
            "地方菜系/川菜", "地方菜系/粤菜", "地方菜系/湘菜",
            "火锅", "日料", "西餐", "东南亚菜", "烧烤",
        ], (80, 250), ["聚餐好去处", "人均100以内", "约会餐厅"]),
        ("快捷简餐", [
            "小吃快餐/中式简餐", "小吃快餐/西式快餐", "小吃快餐/面食",
            "小吃快餐/粉面", "便当/轻食",
        ], (20, 60), ["附近快餐", "外卖推荐", "工作餐"]),
        ("饮品甜点小吃", [
            "咖啡", "奶茶", "甜品", "果汁", "面包烘焙",
        ], (15, 45), ["下午茶", "网红奶茶", "低糖饮品"]),
    ]
    SHOP_NAMES_POOL = {
        "品质就餐": ["蜀香阁", "粤满楼", "湘厨小馆", "海底捞", "小龙坎",
                     "鱼乐湾", "松屋日料", "必胜客"],
        "快捷简餐": ["沙县小吃", "兰州拉面", "永和大王", "麦当劳",
                     "老乡鸡", "真功夫"],
        "饮品甜点小吃": ["瑞幸咖啡", "喜茶", "奈雪の茶", "星巴克",
                         "蜜雪冰城", "鲍师傅"],
    }
    PRODUCT_POOL = {
        "品质就餐": ["双人套餐", "招牌菜", "三人餐", "火锅底料套餐"],
        "快捷简餐": ["单人餐", "经典套餐", "加料面", "招牌饭"],
        "饮品甜点小吃": ["大杯拿铁", "招牌奶茶", "芒果冰", "面包组合"],
    }

    result = {}
    for section_name, cuisine_pool, price_range, search_pool in DINING_SECTIONS:
        n_cuisines = rng.randint(2, 4)
        cuisines = rng.sample(cuisine_pool, k=min(n_cuisines, len(cuisine_pool)))
        low, high = price_range
        avg_price = rng.randint(low, high)
        categories = [f"{c}（平均{avg_price + rng.randint(-10, 20)}元）" for c in cuisines]

        shop_pool = SHOP_NAMES_POOL.get(section_name, ["某店"])
        prod_pool = PRODUCT_POOL.get(section_name, ["套餐"])
        orders = []
        for _ in range(rng.randint(2, 4)):
            orders.append({
                "店铺": rng.choice(shop_pool),
                "商品": rng.choice(prod_pool),
            })

        result[section_name] = {
            "常消费品类": categories,
            "常消费均价区间": f"{low}~{high}元",
            "商户星级区间": f"{round(rng.uniform(4.0, 4.5), 1)}~{round(rng.uniform(4.5, 4.9), 1)}星",
            "偏好消费时段": f"{rng.choice(['07:00', '11:00', '11:30', '17:00', '18:00'])}-{rng.choice(['09:00', '13:30', '14:00', '20:30', '21:00'])}",
            "常消费距离区间": f"{rng.choice([300, 500, 800])}~{rng.choice([2000, 3000, 5000])}m",
            "近期订单": orders,
            "搜索记录": rng.sample(search_pool + ["好吃的", "评分高"], k=min(3, len(search_pool))),
        }
    return result
