from __future__ import annotations

import random
from datetime import timedelta
from typing import Any

from ....core.http_clients import GaodeClient, LLMClient
from .context import context_for_llm, design_delivery_context


class BlueprintSynthesisError(Exception):
    """Hard-reject signal raised during blueprint design / address resolution.
    Mirrors task_synthesizer.TaskSynthesisError semantically; raised before the
    synthesizer takes over so blueprint-stage rejects (e.g. third-party POI not
    found) fail in the same skipped-bucket as instruction/rubric rejects.
    """


ADDRESS_ANCHORS = {"home", "work", "third_party_place", "third_party_home", "hotel"}
OPERATION_TYPES = {"create_order", "cancel_order", "modify_order"}

# Operation skeletons. `modify_existing` was removed (recipe_v5): the benchmark
# has 0% standalone modify tasks, so a modify shape only taught off-distribution
# behavior. Cancel still covers "取消/重下" which is the real benchmark slice.
# modify_then_create added (recipe_v5_patched): benchmark has 6% modify+reorder
# composite tasks (modify note/quantity on existing order + place new orders).
SHAPE_NAMES = ["single_create", "multi_create", "cancel_then_create", "third_party_create", "modify_then_create"]
# Skeleton mix aligned to benchmark: single 25 / multi 60 / cancel 15 / modify 6.
# third_party_create is reached only via the single skeleton's sub_type, so it
# carries no standalone random weight here.
SHAPE_WEIGHTS = [25, 60, 15, 0, 6]

# Three-piece constraint pack every skeleton enforces (benchmark: 87% of tasks
# carry address+time+product simultaneously).
THREE_PIECE_RUBRIC_TYPES = ["配送地址", "时间约束", "商品内容"]

# Orthogonal injection probabilities (benchmark coverage + a 10-15% uplift to
# compensate for teacher failure on the harder implicit variants):
#   地址指代 (eval 71%), 语义时间 (eval 27%), 历史依赖 (eval 24%).
IMPLICITNESS_PROBS = {
    "address_reference": 0.80,
    "semantic_time": 0.35,
    "history_dependency": 0.30,
}
# Store constraint (rating/non-chain/brand) is an optional 4th rubric type;
# benchmark store-constraint coverage is 31%.
STORE_CONSTRAINT_PROB = 0.30
# existing_orders coverage: cancel skeleton always carries a prior order; multi
# carries one 30% of the time (for "再来一单"/"和上次一样" history dependency).
MULTI_EXISTING_ORDER_PROB = 0.30

CATEGORY_SPECS: dict[str, dict[str, Any]] = {
    "single": {
        "shapes": [("single_create", 80), ("third_party_create", 20)],
        "rubric_range": (4, 7),
        "required_rubric_types": list(THREE_PIECE_RUBRIC_TYPES),
        "prompt_emphasis": (
            "本任务是【单订单】骨架，强制包含三件套约束：配送地址、送达时间、商品内容。"
            "instructions必须能让模型同时满足这三类约束。"
            "注意：最短配送时间为25分钟（距离0m），deadline_minutes不应低于26分钟。"
        ),
        "sub_types": {
            "single_standard": {
                "shape": "single_create",
                "prompt_hint": "普通单订单，送到用户家或公司。三件套（地址+时间+商品）齐全。",
            },
            "single_third_party": {
                "shape": "third_party_create",
                "prompt_hint": "送到第三方地址（朋友家/酒店/客户处）。instructions包含对方偏好和第三方地址指代。",
                "anchor_hint": "third_party_home",
            },
        },
    },
    "multi": {
        "shapes": [("multi_create", 100)],
        "rubric_range": (6, 11),
        "required_rubric_types": list(THREE_PIECE_RUBRIC_TYPES),
        "prompt_emphasis": (
            "本任务是【多订单】骨架，需要同时下多个订单，每单都带三件套约束"
            "（各自的配送地址、送达时间、商品内容）。rubrics必须覆盖每个订单的约束。"
        ),
        "sub_types": {
            "same_address_multi_store": {
                "shape": "multi_create",
                "prompt_hint": "同一配送地址、不同商家的2+订单（如正餐+饮品分别下单）。operations含2+个create_order，用不同query_keywords，地址相同。",
            },
            "multi_address_multi_store": {
                "shape": "multi_create",
                "prompt_hint": "不同配送地址（如家一单、公司一单）、不同商家的2个订单。operations含2个create_order，分别指向不同address_id。",
                "multi_address": True,
            },
            "same_address_3store": {
                "shape": "multi_create",
                "prompt_hint": "同一配送地址、3家不同商家的3个订单（如正餐+饮品+甜品分别下单）。operations含3个create_order，用不同query_keywords，地址相同。",
            },
        },
    },
    "cancel": {
        "shapes": [("cancel_then_create", 100)],
        "rubric_range": (5, 9),
        "required_rubric_types": ["取消/修改"],
        "prompt_emphasis": (
            "本任务是【取消/重下】骨架，环境中已有订单。"
            "必须先查到旧订单再取消对应order_id，不能瞎猜。rubrics必须包含取消状态确认。"
        ),
        "sub_types": {
            "simple_cancel": {
                "shape": "cancel_then_create",
                "prompt_hint": "只取消旧单，不重新下单。operations只有1个cancel_order。rubrics必须包含'订单X应成功取消'。",
            },
            "cancel_reorder": {
                "shape": "cancel_then_create",
                "prompt_hint": "取消旧单后重新点不同商品。operations含cancel_order+create_order。rubrics同时包含取消确认和新订单的三件套要求（地址+时间+商品）。时间约束通过正交注入自然覆盖，无需强制。",
            },
            "cancel_reorder_multi": {
                "shape": "cancel_then_create",
                "prompt_hint": "取消旧单后重新下多个订单（如取消一单后分两家重点，正餐+饮品）。operations含cancel_order+2个create_order，地址相同。rubrics包含取消确认和每个新订单的约束。",
            },
        },
    },
    "modify": {
        "shapes": [("modify_then_create", 100)],
        "rubric_range": (4, 8),
        "required_rubric_types": ["修改确认"],
        "prompt_emphasis": (
            "本任务是【修改+新下单】骨架，环境中已有订单需要修改备注或数量。"
            "必须先查到旧订单再调用modify_delivery_order修改，不能取消重下。rubrics必须包含修改后字段的确认。"
        ),
        "sub_types": {
            "modify_reorder": {
                "shape": "modify_then_create",
                "prompt_hint": "修改已有订单的备注或数量，同时新下1个或多个订单。operations含modify_order+1-2个create_order。modify_target优先选note（改备注）或quantity（改数量）。rubrics包含修改确认和新订单的三件套要求。",
            },
        },
    },
}


def design_delivery_blueprint(
    profile: dict[str, Any],
    gaode: GaodeClient,
    llm: LLMClient,
    rng: random.Random,
    forced_shape: str | None = None,
    forced_category: str | None = None,
    forced_sub_type: str | None = None,
    phrasing_mix: dict[str, Any] | None = None,
) -> dict[str, Any]:
    category_spec = CATEGORY_SPECS.get(forced_category or "") or {}
    sub_type_spec: dict[str, Any] = {}
    if forced_sub_type and category_spec:
        sub_type_spec = category_spec.get("sub_types", {}).get(forced_sub_type, {})
    elif category_spec:
        sub_types = category_spec.get("sub_types", {})
        if sub_types:
            forced_sub_type = rng.choice(list(sub_types.keys()))
            sub_type_spec = sub_types[forced_sub_type]

    effective_shape = forced_shape
    if not effective_shape and sub_type_spec:
        effective_shape = sub_type_spec.get("shape")
    if not effective_shape and category_spec:
        shapes = category_spec.get("shapes", [])
        if shapes:
            names, weights = zip(*shapes)
            effective_shape = rng.choices(names, weights=weights, k=1)[0]

    context = design_delivery_context(profile, llm, rng)
    if sub_type_spec.get("deadline_minutes_range"):
        lo, hi = sub_type_spec["deadline_minutes_range"]
        context["delivery_time"] = context["current_time"] + timedelta(minutes=rng.randint(lo, hi))

    seed = _seed_blueprint(profile, context, rng, forced_shape=effective_shape,
                           forced_category=forced_category, forced_sub_type=forced_sub_type)
    target_shape = seed["shape"]

    category_prompt = ""
    if category_spec:
        category_prompt = "\n" + category_spec.get("prompt_emphasis", "")
    if sub_type_spec:
        category_prompt += "\n子类型要求：" + sub_type_spec.get("prompt_hint", "")

    semantic = llm.complete_json(
        system_prompt=(
            "你是VitaBench外卖任务蓝图设计器。请基于一次生活场景，设计一个更接近真实VitaBench的外卖任务。"
            "只输出JSON，字段为 task_shape,address_targets,operations,instruction_notes。"
            "task_shape含 has_initial_orders,has_third_party_address,has_multiple_orders,has_order_change。"
            "address_targets为数组，每项含 address_id,anchor,label,address_hint,recipient,keywords。"
            "anchor可选home,work,third_party_place,third_party_home,hotel。"
            "operations为数组，每项含 op_id,type,address_id,meal_period,recipient,query_keywords,"
            "reason,deadline_minutes,status,note,product_count,source_order_id。type可选create_order,cancel_order。"
            "必须严格遵守 user_payload.target_shape 和 user_payload.allowed_operations。"
            "如果 target_shape 不含 cancel，不得添加取消、退订、修改已有订单、已有订单相关操作。"
            "如果 target_shape 不是 third_party_create，不得添加酒店、朋友家、第三方地址等非用户家庭/工作地址。"
            "如果 target_shape 是 single_create，只生成一个 create_order。"
            "职业和性格是弱背景，不要为体现职业/性格硬写术语。"
            + category_prompt
        ),
        user_payload={
            "profile": _visible_profile(profile),
            "base_context": context_for_llm(context),
            "target_shape": target_shape,
            "allowed_operations": [op["type"] for op in seed["operations"]],
            "target_skeleton": blueprint_for_llm(seed),
            "home_address": profile.get("家庭住址"),
            "work_address": profile.get("工作地址"),
            "distribution_note": "多数任务应是普通下单；取消/重下、帮别人点只在 target_shape 指定时出现。",
        },
    )
    blueprint = _normalize_blueprint(profile, context, semantic, seed, rng, forced_shape=target_shape)
    _resolve_blueprint_addresses(profile, blueprint, gaode, rng)

    if forced_category:
        blueprint["category"] = forced_category
        blueprint["sub_type"] = forced_sub_type
        blueprint["category_prompt_emphasis"] = category_spec.get("prompt_emphasis", "")
        blueprint["sub_type_prompt_hint"] = sub_type_spec.get("prompt_hint", "")
        blueprint["required_rubric_types"] = category_spec.get("required_rubric_types", [])
        blueprint["rubric_range"] = category_spec.get("rubric_range", (4, 10))

    # Orthogonal injections: roll once per task so the synthesizer prompt and
    # downstream rubric generation can enforce these dimensions at the benchmark
    # mix (see IMPLICITNESS_PROBS / STORE_CONSTRAINT_PROB).
    blueprint["injections"] = _roll_injections(target_shape, forced_sub_type, rng, phrasing_mix=phrasing_mix)

    return blueprint


# v7 phrasing-mode injection axis — ETA-only (the highest-ROI fix bucket).
# 50% of v6 reward=0 unmet rubrics and 61% of reward=0 tasks fail on
# delivery-time; meanwhile v5+v6 SFT sees "X 点左右" only 1.4% of the time,
# "X 点-Y 点 区间" 0%, "X 点之后" 0%. The mix below over-samples the four
# thin/missing buckets so SFT actually learns them.
# `time_phrasing` is one of: before, around, window, after, minutes_within, any.
# Other phrasing flags (tag/fuzzy/implicit/combo) are intentionally NOT added —
# their failure share is small and they need separate prompt+gate work; v7 keeps
# scope tight to ship.
DEFAULT_TIME_PHRASING_WEIGHTS = {
    "before": 25,
    "around": 25,
    "window": 18,
    "after": 12,
    "minutes_within": 10,
    "any": 10,
}


def _roll_injections(
    shape: str,
    sub_type: str | None,
    rng: random.Random,
    phrasing_mix: dict[str, Any] | None = None,
) -> dict[str, bool]:
    """Sample orthogonal task dimensions at benchmark-aligned probabilities."""
    injections = {
        "address_reference": rng.random() < IMPLICITNESS_PROBS["address_reference"],
        "semantic_time": rng.random() < IMPLICITNESS_PROBS["semantic_time"],
        "history_dependency": rng.random() < IMPLICITNESS_PROBS["history_dependency"],
        "store_constraint": rng.random() < STORE_CONSTRAINT_PROB,
    }
    # existing_orders: cancel skeleton always carries a prior order; multi carries
    # one MULTI_EXISTING_ORDER_PROB of the time for "再来一单"/"和上次一样".
    if shape == "cancel_then_create":
        injections["existing_orders"] = True
    elif shape == "multi_create":
        injections["existing_orders"] = rng.random() < MULTI_EXISTING_ORDER_PROB
    else:
        injections["existing_orders"] = False
    # v7 ETA phrasing flag. recipe `phrasing_mix.time_phrasing` (optional) is a
    # dict label -> weight that overrides the defaults.
    mix = phrasing_mix or {}
    tp_weights = dict(DEFAULT_TIME_PHRASING_WEIGHTS)
    if isinstance(mix.get("time_phrasing"), dict):
        for k, v in mix["time_phrasing"].items():
            try:
                tp_weights[str(k)] = float(v)
            except (TypeError, ValueError):
                pass
    labels, weights = zip(*tp_weights.items())
    injections["time_phrasing"] = rng.choices(labels, weights=weights, k=1)[0]
    return injections


def blueprint_for_llm(blueprint: dict[str, Any]) -> dict[str, Any]:
    payload = dict(blueprint)
    payload["base_context"] = context_for_llm(blueprint["base_context"])
    payload["current_time"] = blueprint["current_time"].strftime("%Y-%m-%d %H:%M:%S")
    payload["address_targets"] = [
        {k: v for k, v in target.items() if k != "location"}
        | {"location": target.get("location")}
        for target in blueprint.get("address_targets", [])
    ]
    return payload


def _seed_blueprint(
    profile: dict[str, Any],
    context: dict[str, Any],
    rng: random.Random,
    forced_shape: str | None = None,
    forced_category: str | None = None,
    forced_sub_type: str | None = None,
) -> dict[str, Any]:
    """Build a deterministic blueprint skeleton as LLM input seed.

    The result is fed to the LLM prompt as `target_skeleton` so the LLM
    has a concrete shape / address_targets / operations frame to riff on.
    The LLM's output is then strictly validated by `_normalize_blueprint`;
    this seed itself is NOT used as a per-field fallback.
    """
    shapes = set(SHAPE_NAMES)
    shape = forced_shape if forced_shape in shapes else rng.choices(
        SHAPE_NAMES,
        weights=SHAPE_WEIGHTS,
        k=1,
    )[0]
    address_targets = [_base_address_target(context)]
    operations: list[dict[str, Any]] = []

    category_spec = CATEGORY_SPECS.get(forced_category or "") or {}
    sub_type_spec: dict[str, Any] = {}
    if forced_sub_type and category_spec:
        sub_type_spec = category_spec.get("sub_types", {}).get(forced_sub_type, {})

    if shape == "third_party_create":
        anchor_hint = sub_type_spec.get("anchor_hint")
        if anchor_hint:
            target = _third_party_target(profile, context, rng)
            target["anchor"] = anchor_hint
        else:
            target = _third_party_target(profile, context, rng)
        address_targets.append(target)
        operations.append(_create_operation("OP1", "ADDR_THIRD_1", context, rng, recipient="朋友"))
    elif shape == "multi_create":
        # multi_address_multi_store routes the second order to a distinct
        # address (home+work); otherwise both orders share ADDR_MAIN.
        if sub_type_spec.get("multi_address"):
            second_target = _secondary_address_target(profile, context, rng)
            address_targets.append(second_target)
            operations.append(_create_operation("OP1", "ADDR_MAIN", context, rng))
            operations.append(_create_operation("OP2", second_target["address_id"], context, rng, recipient=_secondary_recipient(context, rng)))
        else:
            # same_address_multi_store: 2 orders (~73%) or 3 orders (~27%)
            # aligned to benchmark distribution (2-order 45%, 3-order 17% of all tasks)
            n_orders = rng.choices([2, 3], weights=[73, 27])[0]
            operations.append(_create_operation("OP1", "ADDR_MAIN", context, rng))
            operations.append(_create_operation("OP2", "ADDR_MAIN", context, rng, recipient=_secondary_recipient(context, rng)))
            if n_orders == 3:
                operations.append(_create_operation("OP3", "ADDR_MAIN", context, rng, recipient=_secondary_recipient(context, rng)))
    elif shape == "cancel_then_create":
        operations.append(_cancel_operation("OP_CANCEL_1", "ADDR_MAIN", context))
        if forced_sub_type == "simple_cancel":
            pass  # 只取消，不重下
        elif forced_sub_type == "cancel_reorder_multi":
            operations.append(_create_operation("OP1", "ADDR_MAIN", context, rng))
            operations.append(_create_operation("OP2", "ADDR_MAIN", context, rng))
        else:
            operations.append(_create_operation("OP1", "ADDR_MAIN", context, rng))
    elif shape == "modify_then_create":
        modify_target = rng.choices(["note", "quantity"], weights=[70, 30])[0]
        operations.append(_modify_operation("OP_MODIFY_1", "ADDR_MAIN", context, modify_target))
        operations.append(_create_operation("OP1", "ADDR_MAIN", context, rng))
    else:
        operations.append(_create_operation("OP1", "ADDR_MAIN", context, rng))

    return {
        "task_shape": {
            "has_initial_orders": any(op["type"] in {"cancel_order", "modify_order"} for op in operations),
            "has_third_party_address": shape == "third_party_create",
            "has_multiple_orders": len(operations) > 1,
            "has_order_change": any(op["type"] in {"cancel_order", "modify_order"} for op in operations),
        },
        "shape": shape,
        "base_context": context,
        "current_time": context["current_time"],
        "address_targets": address_targets,
        "operations": operations,
        "instruction_notes": [],
    }


def _normalize_blueprint(
    profile: dict[str, Any],
    context: dict[str, Any],
    semantic: dict[str, Any],
    seed: dict[str, Any],
    rng: random.Random,
    forced_shape: str | None = None,
) -> dict[str, Any]:
    """Strictly validate LLM blueprint output. Raise on missing/invalid fields.

    The `seed` argument is here only to (a) tell the shape coercer which
    operation types are legal for this skeleton and (b) supply the deterministic
    address-target id namespace so cross-stage refs (e.g. third_party_create's
    address slot) line up. It is NOT a per-field fallback — any LLM output
    that's missing required fields raises BlueprintSynthesisError so the
    orchestrator skips this task.
    """
    if forced_shape:
        semantic = _coerce_semantic_to_shape(semantic, seed, forced_shape)
    targets = semantic.get("address_targets")
    if not isinstance(targets, list) or not targets:
        raise BlueprintSynthesisError(
            f"LLM 未产出 address_targets: {targets!r}"
        )
    normalized_targets: list[dict[str, Any]] = []
    seen_target_ids: set[str] = set()
    max_targets = 2 if forced_shape in {"third_party_create", "multi_create"} else 1
    for raw in targets[:max_targets]:
        if not isinstance(raw, dict):
            continue
        address_id = str(raw.get("address_id") or f"ADDR_{len(normalized_targets) + 1}")
        if address_id in seen_target_ids:
            continue
        seen_target_ids.add(address_id)
        anchor = raw.get("anchor")
        if anchor not in ADDRESS_ANCHORS:
            anchor = "home" if context.get("anchor") == "home" else "work"
        # cohabit persona × third_party_home is logically inconsistent (the
        # partner is already at user's home). Downgrade to hotel so geocoding /
        # POI search still has a valid third-party meaning.
        if anchor == "third_party_home" and _persona_cohabits(profile):
            anchor = "hotel"
        recipient = str(raw.get("recipient") or "自己")
        if _persona_cohabits(profile) and recipient in _PARTNER_RECIPIENTS_GEN:
            recipient = "朋友"
        normalized_targets.append(
            {
                "address_id": address_id,
                "anchor": anchor,
                "label": str(raw.get("label") or _label_for_anchor(anchor)),
                "address_hint": str(raw.get("address_hint") or ""),
                "recipient": recipient,
                "keywords": _string_list(raw.get("keywords")) or _default_keywords_for_anchor(anchor),
            }
        )
    if not normalized_targets:
        raise BlueprintSynthesisError(
            f"LLM address_targets 中无任何 dict 可用: {targets!r}"
        )

    target_ids = {target["address_id"] for target in normalized_targets}
    main_target_id = normalized_targets[0]["address_id"]
    operations = semantic.get("operations")
    if not isinstance(operations, list) or not operations:
        raise BlueprintSynthesisError(
            f"LLM 未产出 operations: {operations!r}"
        )
    operations = _filter_operations_for_shape(operations, forced_shape)
    if not operations:
        raise BlueprintSynthesisError(
            f"LLM operations 经 shape 过滤后为空 (shape={forced_shape!r})"
        )
    normalized_ops: list[dict[str, Any]] = []
    for raw in operations[:4]:
        if not isinstance(raw, dict):
            continue
        op_type = raw.get("type")
        if op_type not in OPERATION_TYPES:
            op_type = "create_order"
        address_id = str(raw.get("address_id") or main_target_id)
        if address_id not in target_ids:
            address_id = main_target_id
        product_count = _safe_int(raw.get("product_count"), default=1)
        normalized_ops.append(
            {
                "op_id": str(raw.get("op_id") or f"OP{len(normalized_ops) + 1}"),
                "type": op_type,
                "address_id": address_id,
                "meal_period": str(raw.get("meal_period") or context.get("meal_period") or "正餐"),
                "recipient": str(raw.get("recipient") or _target_by_id(normalized_targets, address_id).get("recipient") or "自己"),
                "query_keywords": _string_list(raw.get("query_keywords")) or context.get("query_keywords") or ["美食"],
                "reason": str(raw.get("reason") or context.get("occasion") or "临时想点外卖"),
                "deadline_minutes": max(26, min(_safe_int(raw.get("deadline_minutes"), default=45), 360)),
                "status": _normalize_status(raw.get("status"), op_type, rng),
                "note": str(raw.get("note") or ""),
                "product_count": max(1, min(product_count, 3)),
                "source_order_id": str(raw.get("source_order_id") or ""),
            }
        )
    if not normalized_ops:
        raise BlueprintSynthesisError(
            f"LLM operations 中无任何 dict 可用: {operations!r}"
        )
    if forced_shape in {"single_create", "multi_create", "third_party_create", None} and not any(op["type"] == "create_order" for op in normalized_ops):
        raise BlueprintSynthesisError(
            f"shape={forced_shape!r} 要求至少一个 create_order，LLM 未产出"
        )

    has_initial = any(op["type"] == "cancel_order" for op in normalized_ops)
    has_third = any(_target_by_id(normalized_targets, op["address_id"]).get("anchor") in {"third_party_place", "third_party_home", "hotel"} for op in normalized_ops)
    return {
        "task_shape": {
            "has_initial_orders": has_initial,
            "has_third_party_address": has_third,
            "has_multiple_orders": len(normalized_ops) > 1,
            "has_order_change": has_initial,
        },
        "shape": forced_shape or seed["shape"],
        "base_context": context,
        "current_time": context["current_time"],
        "address_targets": normalized_targets,
        "operations": normalized_ops,
        "instruction_notes": _string_list(semantic.get("instruction_notes")),
    }


def _coerce_semantic_to_shape(
    semantic: dict[str, Any],
    seed: dict[str, Any],
    forced_shape: str,
) -> dict[str, Any]:
    """Filter LLM-supplied operations/address_targets to those legal for the
    forced shape. Empty results pass through; `_normalize_blueprint` will raise.

    The `seed` argument is used only to read the deterministic third-party
    address_id namespace (so cross-stage refs line up); it is not used as a
    fallback for missing fields.
    """
    allowed = {
        "single_create": {"create_order"},
        "multi_create": {"create_order"},
        "third_party_create": {"create_order"},
        "cancel_then_create": {"cancel_order", "create_order"},
        "modify_then_create": {"modify_order", "create_order"},
    }.get(forced_shape, {"create_order"})
    coerced = dict(semantic) if isinstance(semantic, dict) else {}
    coerced["operations"] = [
        op for op in coerced.get("operations", [])
        if isinstance(op, dict) and op.get("type") in allowed
    ]
    if forced_shape != "third_party_create":
        coerced["address_targets"] = [
            target for target in coerced.get("address_targets", [])
            if isinstance(target, dict) and target.get("anchor") in {"home", "work"}
        ]
    return coerced


def _filter_operations_for_shape(
    operations: list[Any],
    forced_shape: str | None,
) -> list[Any]:
    """Return operations whose type is legal for the forced shape.

    Empty result is allowed and signals "LLM omitted required ops" — the
    caller raises BlueprintSynthesisError.
    """
    if not forced_shape:
        return operations
    allowed = {
        "single_create": {"create_order"},
        "multi_create": {"create_order"},
        "third_party_create": {"create_order"},
        "cancel_then_create": {"cancel_order", "create_order"},
        "modify_then_create": {"modify_order", "create_order"},
    }.get(forced_shape)
    if not allowed:
        return operations
    filtered = [op for op in operations if isinstance(op, dict) and op.get("type") in allowed]
    if forced_shape == "single_create":
        return filtered[:1]
    if forced_shape == "multi_create":
        return filtered[:3]
    if forced_shape == "third_party_create":
        return filtered[:1]
    if forced_shape == "cancel_then_create":
        cancel_ops = [op for op in filtered if op.get("type") == "cancel_order"][:1]
        if not cancel_ops:
            return []  # LLM omitted required cancel_order — caller will raise
        create_ops = [op for op in filtered if op.get("type") == "create_order"][:1]
        return cancel_ops + create_ops
    if forced_shape == "modify_then_create":
        modify_ops = [op for op in filtered if op.get("type") == "modify_order"][:1]
        if not modify_ops:
            return []  # LLM omitted required modify_order — caller will raise
        create_ops = [op for op in filtered if op.get("type") == "create_order"][:2]
        return modify_ops + create_ops
    return filtered


def _resolve_blueprint_addresses(
    profile: dict[str, Any],
    blueprint: dict[str, Any],
    gaode: GaodeClient,
    rng: random.Random,
) -> None:
    city = str(profile.get("常住地") or "上海")
    for idx, target in enumerate(blueprint["address_targets"]):
        anchor = target["anchor"]
        if anchor == "home":
            target["location"] = _profile_location(profile, "home")
            continue
        if anchor == "work":
            target["location"] = _profile_location(profile, "work")
            continue
        # Third-party address: pull a REAL POI (hotel / community / office) from
        # gaode.search_around centered on the user's home, instead of fabricating
        # `{city}{label}` from a vague hint. The POI's name + formatted address
        # are written back into the target so downstream instruction generation
        # has a concrete address to ground on. See finding.md v7 plan #1 / #4
        # and SYN_DELIVERY_0227/0228/0230/0231/0233/0238 for the v6 cases this
        # replaces.
        location = _resolve_third_party_via_poi(profile, target, gaode, rng, city)
        if location is None:
            raise BlueprintSynthesisError(
                f"third-party POI not found for anchor={anchor!r} city={city!r} "
                f"hint={target.get('address_hint') or target.get('label')!r}; "
                f"refusing to fabricate fallback (v7-A)."
            )
        target["location"] = location
        # Bake POI name into hint/label so the downstream LLM prompt and the
        # rubric writer see a concrete reference, not "市中心酒店".
        poi_name = str(location.get("address") or "")
        if poi_name:
            target["address_hint"] = poi_name
            if anchor == "hotel" or any(tail in poi_name for tail in ("酒店", "宾馆", "饭店")):
                target["label"] = poi_name
            elif target.get("label") in ("朋友家", "男朋友家", "女朋友家", "同学家", "市中心酒店", "朋友住的酒店", "来旅游朋友的酒店", "探班地点", "朋友公司", "聚会地点"):
                target["label"] = poi_name


_POI_KEYWORDS_BY_ANCHOR = {
    "hotel": ("酒店", "宾馆"),
    "third_party_home": ("小区", "公寓"),
    "third_party_place": ("写字楼", "办公"),
}


def _resolve_third_party_via_poi(
    profile: dict[str, Any],
    target: dict[str, Any],
    gaode: GaodeClient,
    rng: random.Random,
    city: str,
) -> dict[str, Any] | None:
    """Search a real POI near the user's home matching the third-party anchor.
    Returns None if gaode is disabled, search fails, or no POI is found.
    """
    if not gaode.enabled:
        return None
    base = profile.get("家庭坐标") or profile.get("工作坐标")
    if not isinstance(base, dict):
        return None
    try:
        center_lon = float(base.get("longitude"))
        center_lat = float(base.get("latitude"))
    except (TypeError, ValueError):
        return None
    location_str = f"{center_lon},{center_lat}"
    anchor = target.get("anchor")
    keyword_choices = list(_POI_KEYWORDS_BY_ANCHOR.get(anchor, ("", )))
    # Also try the LLM-supplied hint/label as keyword (it may carry useful
    # signal like "酒店" or "公寓"); deduplicate.
    extra = target.get("address_hint") or target.get("label") or ""
    if isinstance(extra, str) and extra and extra not in keyword_choices:
        keyword_choices.insert(0, extra)
    for keyword in keyword_choices:
        if not keyword:
            continue
        try:
            pois = gaode.search_around(
                location=location_str,
                keywords=keyword,
                radius=4000,
                page_size=20,
                page_num=1,
                sortrule="distance",
            )
        except Exception:
            continue
        if not pois:
            continue
        # Pick a random POI from the first page so successive tasks don't all
        # collide on the nearest one.
        candidates = [p for p in pois if isinstance(p, dict) and p.get("location") and p.get("name")]
        if not candidates:
            continue
        chosen = rng.choice(candidates)
        loc = str(chosen.get("location") or "")
        if "," not in loc:
            continue
        try:
            longitude, latitude = [float(x) for x in loc.split(",", 1)]
        except ValueError:
            continue
        name = str(chosen.get("name") or "").strip()
        addr = str(chosen.get("address") or "").strip()
        formatted = f"{addr}{name}" if addr and name and name not in addr else (addr or name)
        if not formatted:
            continue
        return {"address": formatted, "longitude": longitude, "latitude": latitude}
    return None


def _profile_location(profile: dict[str, Any], anchor: str) -> dict[str, Any]:
    if anchor == "work":
        coords = profile["工作坐标"]
        return {"address": profile["工作地址"], "longitude": coords["longitude"], "latitude": coords["latitude"]}
    coords = profile["家庭坐标"]
    return {"address": profile["家庭住址"], "longitude": coords["longitude"], "latitude": coords["latitude"]}


def _base_address_target(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "address_id": "ADDR_MAIN",
        "anchor": context.get("anchor") or "home",
        "label": "本次主要配送地址",
        "address_hint": "",
        "recipient": "自己",
        "keywords": context.get("query_keywords") or ["美食"],
    }


def _secondary_address_target(
    profile: dict[str, Any],
    context: dict[str, Any],
    rng: random.Random,
) -> dict[str, Any]:
    """A second user-owned address (home/work) for multi_address_multi_store."""
    primary = context.get("anchor") or "home"
    secondary = "work" if primary == "home" else "home"
    return {
        "address_id": "ADDR_SECONDARY",
        "anchor": secondary,
        "label": _label_for_anchor(secondary),
        "address_hint": "",
        "recipient": "自己",
        "keywords": context.get("query_keywords") or ["美食"],
    }


_COHABIT_FAMILY_VALUES = {"情侣同居", "已婚", "有娃", "有孩", "有老人"}
_PARTNER_RECIPIENTS_GEN = {"男朋友", "女朋友", "伴侣", "老公", "老婆", "丈夫", "妻子", "配偶"}


def _persona_cohabits(profile: dict[str, Any]) -> bool:
    """User shares home with partner/family — third_party_home (送到男朋友家)
    becomes a logical contradiction: the partner is already at the user's home.
    See SYN_DELIVERY_0233 for the v6 case that triggered this filter.
    """
    val = profile.get("家庭情况")
    if not isinstance(val, str):
        return False
    return any(v in val for v in _COHABIT_FAMILY_VALUES)


def _third_party_target(profile: dict[str, Any], context: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    cohabit = _persona_cohabits(profile)
    anchor_choices = ["third_party_home", "hotel", "third_party_place"]
    if cohabit:
        anchor_choices = ["hotel", "third_party_place"]
    anchor = rng.choice(anchor_choices)
    labels = {
        "third_party_home": ["朋友家", "男朋友家", "同学家"],
        "hotel": ["朋友住的酒店", "市中心酒店", "来旅游朋友的酒店"],
        "third_party_place": ["探班地点", "朋友公司", "聚会地点"],
    }
    recipient_choices = ["朋友", "同学", "男朋友", "女朋友"]
    if cohabit:
        recipient_choices = [r for r in recipient_choices if r not in _PARTNER_RECIPIENTS_GEN]
    return {
        "address_id": "ADDR_THIRD_1",
        "anchor": anchor,
        "label": rng.choice(labels[anchor]),
        "address_hint": rng.choice(labels[anchor]),
        "recipient": rng.choice(recipient_choices),
        "keywords": context.get("query_keywords") or ["美食"],
    }


def _create_operation(
    op_id: str,
    address_id: str,
    context: dict[str, Any],
    rng: random.Random,
    recipient: str = "自己",
) -> dict[str, Any]:
    return {
        "op_id": op_id,
        "type": "create_order",
        "address_id": address_id,
        "meal_period": context.get("meal_period") or "正餐",
        "recipient": recipient,
        "query_keywords": context.get("query_keywords") or ["美食"],
        "reason": context.get("occasion") or "临时想点外卖",
        "deadline_minutes": rng.choice([35, 45, 55, 70, 90]),
        "status": rng.choice(["paid", "processed", "in-progress", "unpaid"]),
        "note": "",
        "product_count": rng.choice([1, 1, 2]),
        "source_order_id": "",
    }


def _cancel_operation(op_id: str, address_id: str, context: dict[str, Any]) -> dict[str, Any]:
    return {
        "op_id": op_id,
        "type": "cancel_order",
        "address_id": address_id,
        "meal_period": context.get("meal_period") or "正餐",
        "recipient": "自己",
        "query_keywords": context.get("query_keywords") or ["美食"],
        "reason": "刚点的订单不合适，需要取消",
        "deadline_minutes": 0,
        "status": "cancelled",
        "note": "",
        "product_count": 1,
        # Empty: the synthesizer assigns a task-derived id ({task_id}O01),
        # matching the eval env's existing-order id format.
        "source_order_id": "",
    }


def _modify_operation(op_id: str, address_id: str, context: dict[str, Any], modify_target: str = "note") -> dict[str, Any]:
    return {
        "op_id": op_id,
        "type": "modify_order",
        "address_id": address_id,
        "meal_period": context.get("meal_period") or "正餐",
        "recipient": "自己",
        "modify_target": modify_target,  # note / quantity
        "source_order_id": "",
    }


def _target_by_id(targets: list[dict[str, Any]], address_id: str) -> dict[str, Any]:
    for target in targets:
        if target.get("address_id") == address_id:
            return target
    return targets[0]


def _secondary_recipient(context: dict[str, Any], rng: random.Random) -> str:
    participants = [p for p in context.get("participants", []) if p != "自己"]
    return rng.choice(participants or ["同事", "朋友", "孩子"])


def _label_for_anchor(anchor: str) -> str:
    return {
        "home": "家",
        "work": "公司",
        "third_party_place": "第三方地点",
        "third_party_home": "朋友家",
        "hotel": "酒店",
    }.get(anchor, "配送地址")


def _default_keywords_for_anchor(anchor: str) -> list[str]:
    if anchor == "hotel":
        return ["本地菜", "特色菜", "简餐"]
    if anchor in {"third_party_place", "third_party_home"}:
        return ["美食", "甜品", "饮品"]
    return ["美食"]


def _normalize_status(status: Any, op_type: str, rng: random.Random) -> str:
    if op_type == "cancel_order":
        return "cancelled"
    allowed = {"processed", "paid", "in-progress", "unpaid", "delivered"}
    if isinstance(status, str) and status in allowed:
        return status
    return rng.choice(["processed", "paid", "in-progress", "unpaid"])


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _visible_profile(profile: dict[str, Any]) -> dict[str, Any]:
    keys = ["职业", "性别", "年龄段", "常住地", "饮食禁忌", "家庭情况", "消费画像"]
    return {key: profile.get(key) for key in keys}
