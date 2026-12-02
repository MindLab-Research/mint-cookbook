from __future__ import annotations

import re
from typing import Any

from vitabench_synth.core.feasibility_runtime import haversine_m as _haversine_m, run_feasibility_checks

from ..synthesis.context import vita_delivery_minutes


def _delivery_centers(env: dict[str, Any]) -> list[dict[str, Any]]:
    """Delivery anchor coordinates for the task (one per address)."""
    loc = env.get("location")
    if isinstance(loc, dict):
        loc = [loc]
    if not isinstance(loc, list):
        return []
    return [
        c
        for c in loc
        if isinstance(c, dict) and c.get("latitude") is not None and c.get("longitude") is not None
    ]


def _store_distance_m(store: dict[str, Any], env: dict[str, Any]) -> float | None:
    """Resolve a store's distance to its delivery anchor.

    Prefer the precomputed ``distance_m``; if it was stripped from the final
    output (benchmark schema carries no ``distance_m``), recompute from the
    store coordinates against the nearest delivery center so the gate's time
    checks stay live regardless of when they run in the pipeline.
    """
    dist = store.get("distance_m")
    if dist is not None:
        return float(dist)
    loc = store.get("location") or {}
    lat, lon = loc.get("latitude"), loc.get("longitude")
    if lat is None or lon is None:
        return None
    centers = _delivery_centers(env)
    if not centers:
        return None
    return float(min(_haversine_m(c["latitude"], c["longitude"], lat, lon) for c in centers))


def check_task_feasibility(task: dict[str, Any]) -> tuple[bool, list[dict[str, str]]]:
    issues: list[dict[str, str]] = []
    env = task.get("environment") or {}
    stores = env.get("stores") or {}
    criteria = task.get("evaluation_criteria") or {}
    states = criteria.get("expected_states") or []
    rubrics = criteria.get("overall_rubrics") or []
    active_orders = [
        order
        for state in states
        for order in (state.get("required_orders") or [])
        if isinstance(order, dict) and order.get("status") != "cancelled"
    ]

    for state in states:
        for order in state.get("required_orders") or []:
            if order.get("status") == "cancelled":
                continue
            _check_store_exists(order, stores, issues)
            _check_time_feasibility(order, env, stores, issues)
            _check_attribute_format(order, issues)
            _check_price_consistency(order, rubrics, issues)
            _check_product_attributes_in_menu(order, stores, issues)
            _check_product_price_sum(order, stores, issues)
            _check_delivery_time_reachable(order, env, stores, issues)

    _check_rubric_format(rubrics, issues)
    _check_rubric_no_store_names(rubrics, stores, issues)
    _check_rubric_instruction_consistency(task, issues)
    _check_rubric_store_score_consistency(task, active_orders, stores, issues)

    return (len(issues) == 0, issues)


def check_tasks_feasibility(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    return run_feasibility_checks(tasks, check_task=check_task_feasibility)


def _check_store_exists(
    order: dict[str, Any],
    stores: dict[str, Any],
    issues: list[dict[str, str]],
) -> None:
    store_id = order.get("store_id")
    if store_id and store_id not in stores:
        issues.append({
            "type": "store_missing",
            "detail": f"expected store_id {store_id} not in environment.stores",
        })


def _check_time_feasibility(
    order: dict[str, Any],
    env: dict[str, Any],
    stores: dict[str, Any],
    issues: list[dict[str, str]],
) -> None:
    delivery_time_str = order.get("delivery_time")
    env_time_str = env.get("time")
    if not delivery_time_str or not env_time_str:
        return

    from datetime import datetime
    try:
        delivery_time = datetime.strptime(delivery_time_str, "%Y-%m-%d %H:%M:%S")
        current_time = datetime.strptime(env_time_str, "%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return

    deadline_minutes = (delivery_time - current_time).total_seconds() / 60.0
    if deadline_minutes <= 0:
        issues.append({
            "type": "time_infeasible",
            "detail": f"delivery_time {delivery_time_str} is before current_time {env_time_str}",
        })
        return

    store_id = order.get("store_id")
    store = stores.get(store_id) if store_id else None
    candidate_stores = [store] if store else list(stores.values())
    min_delivery = None
    for candidate in candidate_stores:
        if not isinstance(candidate, dict):
            continue
        dist = _store_distance_m(candidate, env)
        if dist is not None:
            dm = vita_delivery_minutes(dist)
            if min_delivery is None or dm < min_delivery:
                min_delivery = dm

    if min_delivery is not None and min_delivery > deadline_minutes:
        issues.append({
            "type": "time_infeasible",
            "detail": f"expected store delivery {min_delivery:.1f}min > deadline {deadline_minutes:.1f}min",
        })


def _check_attribute_format(
    order: dict[str, Any],
    issues: list[dict[str, str]],
) -> None:
    for product in order.get("products") or []:
        attrs = product.get("attributes") or ""
        if not isinstance(attrs, str):
            issues.append({
                "type": "attribute_format",
                "detail": f"product {product.get('product_id')} attributes is not a string: {type(attrs).__name__}",
            })
            continue
        if "," in attrs and len(attrs.split(",")) > 2:
            issues.append({
                "type": "attribute_menu_leak",
                "detail": f"product {product.get('product_id')} attributes looks like a menu: {attrs[:80]}",
            })


def _check_price_consistency(
    order: dict[str, Any],
    rubrics: list[str],
    issues: list[dict[str, str]],
) -> None:
    expected_price = order.get("total_price")
    if not expected_price:
        return
    expected_price = float(expected_price)
    for rubric in rubrics:
        if not isinstance(rubric, str):
            continue
        match = re.search(r"总价应在\s*(\d+(?:\.\d+)?)\s*元", rubric)
        if match:
            rubric_price = float(match.group(1))
            if expected_price > 0 and abs(rubric_price - expected_price) / expected_price > 0.3:
                issues.append({
                    "type": "price_inconsistency",
                    "detail": f"rubric price {rubric_price} vs expected {expected_price} (>30% diff)",
                })


def _check_rubric_format(
    rubrics: list[str],
    issues: list[dict[str, str]],
) -> None:
    for idx, rubric in enumerate(rubrics):
        if not isinstance(rubric, str):
            continue
        if re.search(r"应选择\s*[\[{]", rubric):
            issues.append({
                "type": "rubric_list_format",
                "detail": f"rubric[{idx}] contains list/dict format: {rubric[:80]}",
            })


def _check_rubric_no_store_names(
    rubrics: list[str],
    stores: dict[str, Any],
    issues: list[dict[str, str]],
) -> None:
    store_names = set()
    for store in stores.values():
        name = store.get("name")
        if isinstance(name, str) and len(name) > 2:
            store_names.add(name)
    for idx, rubric in enumerate(rubrics):
        if not isinstance(rubric, str):
            continue
        for name in store_names:
            if name in rubric:
                issues.append({
                    "type": "rubric_has_store_name",
                    "detail": f"rubric[{idx}] contains store name '{name}': {rubric[:80]}",
                })
                break


_SPEC_KEYWORDS_GATE: dict[str, list[str]] = {
    "spice": ["不辣", "微辣", "中辣", "特辣", "重辣"],
    "temperature": ["热", "去冰", "少冰", "冰", "温", "常温"],
    "sugar": ["无糖", "少糖", "半糖", "标准糖", "全糖"],
    "size": ["小杯", "中杯", "大杯", "超大杯", "小份", "大份"],
}

_DIET_CONFLICTS_GATE: dict[str, set[str]] = {
    "忌辣": {"中辣", "特辣", "重辣"},
    "忌重辣": {"特辣", "重辣"},
    "忌生冷": {"冰", "去冰", "少冰"},
}

_SPEC_RE_GATE = re.compile(r"商品?规格应选择(.{1,12})")
_STORE_SCORE_RE = re.compile(r"评分应在\s*(\d+(?:\.\d+)?)\s*(?:分)?(?:及)?以上")


def _check_rubric_instruction_consistency(
    task: dict[str, Any],
    issues: list[dict[str, str]],
) -> None:
    instructions = task.get("instructions") or ""
    criteria = task.get("evaluation_criteria") or {}
    rubrics = criteria.get("overall_rubrics") or []
    profile = (task.get("user_scenario") or {}).get("user_profile") or {}
    diet = profile.get("饮食禁忌") or ""

    inst_specs: dict[str, str] = {}
    for group, keywords in _SPEC_KEYWORDS_GATE.items():
        for kw in keywords:
            if kw in instructions:
                inst_specs[group] = kw
                break

    forbidden: set[str] = set()
    for restriction, blocked in _DIET_CONFLICTS_GATE.items():
        if restriction in diet:
            forbidden |= blocked

    for idx, rubric in enumerate(rubrics):
        if not isinstance(rubric, str):
            continue
        m = _SPEC_RE_GATE.search(rubric)
        if not m:
            continue
        rubric_spec = m.group(1).strip()
        for group, keywords in _SPEC_KEYWORDS_GATE.items():
            if rubric_spec in keywords and group in inst_specs and inst_specs[group] != rubric_spec:
                issues.append({
                    "type": "rubric_instruction_spec_conflict",
                    "detail": f"rubric[{idx}] wants '{rubric_spec}' but instructions say '{inst_specs[group]}'",
                })
        if rubric_spec in forbidden:
            issues.append({
                "type": "rubric_profile_diet_conflict",
                "detail": f"rubric[{idx}] wants '{rubric_spec}' but profile has '{diet}'",
            })


def _check_rubric_store_score_consistency(
    task: dict[str, Any],
    active_orders: list[dict[str, Any]],
    stores: dict[str, Any],
    issues: list[dict[str, str]],
) -> None:
    if not active_orders:
        return
    rubrics = ((task.get("evaluation_criteria") or {}).get("overall_rubrics")) or []
    create_ops = [
        op
        for op in (((task.get("user_goal") or {}).get("operations")) or [])
        if isinstance(op, dict) and op.get("type") == "create_order"
    ]
    for idx, rubric in enumerate(rubrics):
        if not isinstance(rubric, str) or "评分" not in rubric:
            continue
        match = _STORE_SCORE_RE.search(rubric)
        if not match:
            continue
        threshold = float(match.group(1))
        target_indices = _resolve_score_rubric_target_indices(rubric, create_ops, active_orders)
        for order_idx in target_indices:
            if order_idx < 0 or order_idx >= len(active_orders):
                continue
            order = active_orders[order_idx]
            store_id = order.get("store_id")
            store = stores.get(store_id) if store_id else None
            if not store:
                continue
            try:
                score = float(store.get("score"))
            except (TypeError, ValueError):
                continue
            if score + 1e-9 < threshold:
                issues.append({
                    "type": "rubric_store_score_conflict",
                    "detail": (
                        f"rubric[{idx}] requires store score >={threshold:.1f}, "
                        f"but target order {order_idx + 1} store {store_id} has score {score:.1f}"
                    ),
                })


def _resolve_score_rubric_target_indices(
    rubric: str,
    create_ops: list[dict[str, Any]],
    active_orders: list[dict[str, Any]],
) -> list[int]:
    explicit_order = _order_index_from_rubric(rubric)
    if explicit_order is not None:
        return [explicit_order]
    if any(marker in rubric for marker in ("正餐", "主食")):
        idx = _find_operation_index_by_keywords(
            create_ops,
            {"正餐", "主食", "盖饭", "炒饭", "饭", "面", "米线", "粥", "冒菜", "火锅", "烧烤", "双人餐"},
        )
        if idx is not None:
            return [idx]
    if any(marker in rubric for marker in ("饮品", "奶茶", "咖啡", "果茶", "冷饮", "热饮")):
        idx = _find_operation_index_by_keywords(
            create_ops,
            {"饮品", "奶茶", "咖啡", "果茶", "冷饮", "热饮", "美式", "柠檬茶", "酸梅汤"},
        )
        if idx is not None:
            return [idx]
    if any(marker in rubric for marker in ("老人", "长辈")):
        idx = _find_operation_index_by_keywords(create_ops, {"老人", "长辈"})
        if idx is not None:
            return [idx]
    return list(range(len(active_orders)))


def _order_index_from_rubric(rubric: str) -> int | None:
    first_markers = ("第一单", "第一笔订单", "第一个订单", "第一个单")
    second_markers = ("第二单", "第二笔订单", "第二个订单", "第二个单")
    if any(marker in rubric for marker in first_markers):
        return 0
    if any(marker in rubric for marker in second_markers):
        return 1
    return None


def _find_operation_index_by_keywords(
    operations: list[dict[str, Any]],
    keywords: set[str],
) -> int | None:
    for idx, op in enumerate(operations):
        bag = " ".join(
            str(part)
            for part in [
                op.get("reason"),
                " ".join(str(item) for item in (op.get("query_keywords") or [])),
                op.get("recipient"),
            ]
            if part
        )
        if any(keyword in bag for keyword in keywords):
            return idx
    return None


def _check_product_attributes_in_menu(
    order: dict[str, Any],
    stores: dict[str, Any],
    issues: list[dict[str, str]],
) -> None:
    """Verify that each product's expected attributes exist in the store menu."""
    store_id = order.get("store_id")
    store = stores.get(store_id) if store_id else None
    if not store:
        return
    menu = store.get("products") or []
    menu_map: dict[str, list[str]] = {}
    for item in menu:
        pid = item.get("product_id")
        attrs = item.get("attributes") or []
        if isinstance(attrs, str):
            attrs = [a.strip() for a in attrs.split(",") if a.strip()]
        menu_map[pid] = attrs

    for product in order.get("products") or []:
        pid = product.get("product_id")
        expected_attr = (product.get("attributes") or "").strip()
        if not expected_attr or not pid:
            continue
        available = menu_map.get(pid)
        if available is None:
            issues.append({
                "type": "product_not_in_menu",
                "detail": f"product {pid} not found in store {store_id} menu",
            })
            continue
        if available and expected_attr not in available:
            if not any(expected_attr in opt for opt in available):
                issues.append({
                    "type": "attribute_not_available",
                    "detail": f"product {pid} wants '{expected_attr}' but menu only has {available}",
                })


def _check_product_price_sum(
    order: dict[str, Any],
    stores: dict[str, Any],
    issues: list[dict[str, str]],
) -> None:
    """Verify that sum of product prices matches order total_price."""
    store_id = order.get("store_id")
    store = stores.get(store_id) if store_id else None
    if not store:
        return
    menu = store.get("products") or []
    price_map: dict[str, float] = {}
    for item in menu:
        price_map[item.get("product_id")] = float(item.get("price", 0))

    products = order.get("products") or []
    if not products:
        return

    computed_total = 0.0
    all_found = True
    for product in products:
        pid = product.get("product_id")
        qty = int(product.get("quantity", 1))
        if pid in price_map:
            computed_total += price_map[pid] * qty
        else:
            all_found = False

    if not all_found:
        return

    expected_total = float(order.get("total_price", 0))
    if expected_total > 0 and abs(computed_total - expected_total) / expected_total > 0.05:
        issues.append({
            "type": "price_sum_mismatch",
            "detail": (
                f"products sum to {computed_total:.1f} but order total_price is "
                f"{expected_total:.1f} (diff {abs(computed_total - expected_total):.1f})"
            ),
        })


def _check_delivery_time_reachable(
    order: dict[str, Any],
    env: dict[str, Any],
    stores: dict[str, Any],
    issues: list[dict[str, str]],
) -> None:
    """Verify delivery_time is reachable from store distance (not too early or too late)."""
    from datetime import datetime

    delivery_time_str = order.get("delivery_time")
    env_time_str = env.get("time")
    store_id = order.get("store_id")
    if not delivery_time_str or not env_time_str or not store_id:
        return

    store = stores.get(store_id)
    if not store:
        return
    dist = _store_distance_m(store, env)
    if dist is None:
        return

    try:
        delivery_time = datetime.strptime(delivery_time_str, "%Y-%m-%d %H:%M:%S")
        current_time = datetime.strptime(env_time_str, "%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return

    available_minutes = (delivery_time - current_time).total_seconds() / 60.0
    estimated_delivery = vita_delivery_minutes(float(dist))

    if available_minutes < estimated_delivery:
        issues.append({
            "type": "delivery_time_too_tight",
            "detail": (
                f"store {store_id} needs ~{estimated_delivery:.0f}min but "
                f"delivery_time only allows {available_minutes:.0f}min from now"
            ),
        })
        return

    if available_minutes > estimated_delivery + 180:
        issues.append({
            "type": "delivery_time_unrealistic",
            "detail": (
                f"delivery_time allows {available_minutes:.0f}min but store only "
                f"needs ~{estimated_delivery:.0f}min — gap >{available_minutes - estimated_delivery:.0f}min "
                f"makes rubric unreachable (teacher will deliver earlier)"
            ),
        })
