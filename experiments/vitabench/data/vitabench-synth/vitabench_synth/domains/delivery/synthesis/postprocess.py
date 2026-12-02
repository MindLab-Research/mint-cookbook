"""
Normalize synthetic delivery tasks so `environment.stores.*.products.*.attributes`
matches VitaBench `DeliveryDB` / `StoreProduct`: `Union[str, List]` — dicts must not appear.

Integrated into the LangGraph synthesis pipeline after each delivery task is built/reviewed.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any


def normalize_tag_list(value: Any) -> list[str]:
    """`Store.tags` and `StoreProduct.tags` must be list[str] in DeliveryDB."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, str):
        parts = re.split(r"[,，、;；]", value)
        return [p.strip() for p in parts if p.strip()]
    return [str(value)]


def normalize_product_attributes(value: Any) -> list[str]:
    """
    VitaBench `StoreProduct.attributes` is validated as str | list; dict breaks the union.
    We normalize to a flat list[str] of option values (no dimension prefixes).
    """
    if value is None:
        return []
    if isinstance(value, str):
        # _flatten_attr_item already returns list[str]; do NOT wrap again or a
        # 'key:[list]' string becomes the invalid nested list[list[str]].
        return _flatten_attr_item(value)
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if isinstance(item, dict):
                for k, v in item.items():
                    if isinstance(v, list):
                        out.extend(str(x) for x in v)
                    else:
                        out.append(str(v))
            else:
                out.extend(_flatten_attr_item(str(item)))
        return out
    if isinstance(value, dict):
        out = []
        for k, v in value.items():
            if isinstance(v, list):
                out.extend(str(x) for x in v)
            else:
                out.append(str(v))
        return out
    return [str(value)]


_ATTR_DIMENSION_RE = re.compile(
    r'^[\w一-鿿]+\s*[:：]\s*'
    r'[\[【\[](.+?)[\]】\]]$'
)
_ATTR_KV_RE = re.compile(r'^([\w一-鿿]+)\s*[:：]\s*(.+)$')


def _flatten_attr_item(item: str) -> list[str]:
    """Flatten a single attribute string that may contain dimension prefix.

    '辣度: ["不辣", "微辣", "中辣"]' → ['不辣', '微辣', '中辣']
    '辣度:微辣' → ['微辣']
    '不辣' → ['不辣']
    """
    item = item.strip()
    if not item:
        return []
    m = _ATTR_DIMENSION_RE.match(item)
    if m:
        inner = m.group(1)
        try:
            parsed = json.loads(f'[{inner}]')
            return [str(x).strip() for x in parsed if str(x).strip()]
        except (json.JSONDecodeError, ValueError):
            parts = re.split(r'[,，、]\s*', inner)
            return [p.strip().strip('"\'') for p in parts if p.strip().strip('"\'')]
    m = _ATTR_KV_RE.match(item)
    if m:
        val = m.group(2).strip()
        if val.startswith(('[', '[')):
            try:
                parsed = json.loads(val)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except (json.JSONDecodeError, ValueError):
                pass
        return [val]
    return [item]


def _normalize_products_in_store(store: dict[str, Any]) -> None:
    if "tags" in store:
        store["tags"] = normalize_tag_list(store["tags"])
    products = store.get("products")
    if not isinstance(products, list):
        return
    for product in products:
        if not isinstance(product, dict):
            continue
        if "tags" in product:
            product["tags"] = normalize_tag_list(product["tags"])
        if "attributes" in product:
            product["attributes"] = normalize_product_attributes(product["attributes"])


def normalize_delivery_environment_stores(env: dict[str, Any]) -> None:
    stores = env.get("stores")
    if not isinstance(stores, dict):
        return
    for store in stores.values():
        if isinstance(store, dict):
            _normalize_products_in_store(store)


def strip_distance_m_from_stores(env: dict[str, Any]) -> None:
    """Remove distance_m from stores for final output (benchmark format has no distance_m)."""
    stores = env.get("stores")
    if not isinstance(stores, dict):
        return
    for store in stores.values():
        if isinstance(store, dict) and "distance_m" in store:
            del store["distance_m"]


def _select_single_attribute(value: Any) -> str:
    """Collapse a menu-style attribute (list or dict) into a single chosen value."""
    if isinstance(value, str):
        # schema 污染：期望订单的 attributes 被写成了"字符串化的选项全集"
        # （如 "['不辣', '微辣', '中辣', '特辣']"——整个辣度选项列表当成已选属性，
        #  应是单一已选值）。先尝试解析回 list/dict 取首值。详见 0024。
        stripped = value.strip()
        if stripped[:1] in ("[", "{"):
            import ast
            try:
                parsed = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                parsed = None
            if isinstance(parsed, (list, dict)):
                return _select_single_attribute(parsed)
        flat = _flatten_attr_item(value)
        return flat[0] if flat else value
    if isinstance(value, list):
        return str(value[0]) if value else ""
    if isinstance(value, dict):
        for _k, v in value.items():
            if isinstance(v, list) and v:
                return str(v[0])
            return str(v)
        return ""
    return "" if value is None else str(value)


def _normalize_order_product_attributes(order: dict[str, Any]) -> None:
    """Ensure each product.attributes in an order is a single-value string."""
    for product in order.get("products") or []:
        if not isinstance(product, dict):
            continue
        if "attributes" in product:
            product["attributes"] = _select_single_attribute(product["attributes"])


_SCORE_RUBRIC_RE = re.compile(r"评分.*?([0-9]+(?:\.[0-9]+)?)\s*分?[以及]上")


def _max_store_score(task: dict[str, Any]) -> float | None:
    stores = (task.get("environment") or {}).get("stores") or {}
    vals = [
        float(st["score"])
        for st in (stores.values() if isinstance(stores, dict) else stores)
        if isinstance(st, dict) and isinstance(st.get("score"), (int, float))
    ]
    return max(vals) if vals else None


def _fix_score_rubric_reachability_and_transpose(task: dict[str, Any]) -> None:
    """评分 rubric 治本兜底（确定性，补 prompt 软约束之不足）：

    1) 可达性：评分 rubric 要求值 > 候选商家最高分 → 放宽到最高分（向下取 0.1），
       否则任务不可解（世界给不了那么高分的店）。
    2) 透传：存在评分 rubric 但 instructions 无任何评分措辞 → 把评分要求口语化
       追加进 instructions（agent 只能看 instructions，看不到用户画像偏好）。
    详见 skill synth-eval-repair 的 persona-grounded-but-not-transposed 陷阱。
    """
    import math

    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    max_score = _max_store_score(task)

    def cap(r: str) -> str:
        m = _SCORE_RUBRIC_RE.search(r)
        if not m or max_score is None or float(m.group(1)) <= max_score:
            return r
        reachable = math.floor(max_score * 10) / 10
        return r[: m.start(1)] + f"{reachable:g}" + r[m.end(1):]

    if isinstance(criteria.get("overall_rubrics"), list):
        criteria["overall_rubrics"] = [cap(r) if isinstance(r, str) else r for r in criteria["overall_rubrics"]]
    for state in criteria.get("expected_states") or []:
        if isinstance(state, dict) and isinstance(state.get("state_rubrics"), list):
            state["state_rubrics"] = [cap(r) if isinstance(r, str) else r for r in state["state_rubrics"]]

    score_vals = [
        float(_SCORE_RUBRIC_RE.search(r).group(1))
        for r in (criteria.get("overall_rubrics") or [])
        if isinstance(r, str) and _SCORE_RUBRIC_RE.search(r)
    ]
    if not score_vals:
        return
    instr = task.get("instructions")
    if not isinstance(instr, str) or any(w in instr for w in ("评分", "好评", "高分", "口碑", "靠谱", "品质")):
        return
    task["instructions"] = instr.rstrip("，。 ") + f"。记得选评分高点的店，{max(score_vals):g}分以上。"


def _apply_cancel_and_time_fixes_all_paths(task: dict[str, Any]) -> None:
    """把"纯取消 rubric 过滤"和"时间自违反修复"应用到单单+多单两条路径。

    这两个修复原先只在多单 build 路径（_build_delivery_task_from_blueprint）调用，
    单单路径（build_delivery_task）漏接。统一在后处理点兜底，覆盖两条路径。
    两函数均幂等，多单路径已调过一次也安全。
    """
    from .task import (
        _filter_pure_cancel_rubrics,
        _repair_self_violating_time_rubrics,
    )

    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    states = criteria.get("expected_states") or []
    # 用第一个 state 的 required_orders 作为取消/时间判定依据（与 build 路径一致）
    ords = states[0].get("required_orders", []) if states and isinstance(states[0], dict) else []

    if isinstance(criteria.get("overall_rubrics"), list):
        criteria["overall_rubrics"] = _filter_pure_cancel_rubrics(criteria["overall_rubrics"], ords)
    for state in states:
        if isinstance(state, dict) and isinstance(state.get("state_rubrics"), list):
            state["state_rubrics"] = _filter_pure_cancel_rubrics(state["state_rubrics"], ords)

    # 时间自违反修复（改 required_orders 的 delivery_time 使其满足自身时间 rubric）
    rubrics = criteria.get("overall_rubrics") if isinstance(criteria.get("overall_rubrics"), list) else []
    for state in states:
        if isinstance(state, dict):
            _repair_self_violating_time_rubrics(rubrics, state.get("required_orders", []))


def _normalize_environment_stores_stage(task: dict[str, Any]) -> None:
    env = task.get("environment")
    if isinstance(env, dict):
        normalize_delivery_environment_stores(env)


def _normalize_order_attribute_lists_stage(task: dict[str, Any]) -> None:
    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    for state in criteria.get("expected_states") or []:
        if not isinstance(state, dict):
            continue
        for order in state.get("required_orders") or []:
            if isinstance(order, dict):
                _normalize_order_product_attributes(order)
        for order in state.get("optional_orders") or []:
            if isinstance(order, dict):
                _normalize_order_product_attributes(order)


_RUBRIC_PRICE_RE = re.compile(r"(总价应在\s*)(\d+(?:\.\d+)?)(\s*元)")


def _fix_rubric_price_consistency(task: dict[str, Any]) -> None:
    """Fix or remove price rubrics that deviate from expected order totals."""
    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    rubrics = criteria.get("overall_rubrics")
    if not isinstance(rubrics, list):
        return
    order_prices: list[float] = []
    single_product_orders = True
    for state in criteria.get("expected_states") or []:
        for order in (state.get("required_orders") or []):
            if isinstance(order, dict) and order.get("status") != "cancelled":
                tp = order.get("total_price")
                if tp is not None:
                    order_prices.append(float(tp))
                products = order.get("products") or []
                if len(products) > 1:
                    single_product_orders = False
    if not order_prices:
        return
    to_remove: list[int] = []
    for idx, rubric in enumerate(rubrics):
        if not isinstance(rubric, str):
            continue
        m = _RUBRIC_PRICE_RE.search(rubric)
        if not m:
            continue
        rubric_price = float(m.group(2))
        best_order_price = min(order_prices, key=lambda p: abs(p - rubric_price))
        if best_order_price <= 0:
            continue
        deviation = abs(rubric_price - best_order_price) / best_order_price
        if deviation > 0.5:
            to_remove.append(idx)
        elif deviation > 0.1:
            rubrics[idx] = rubric[:m.start(2)] + str(best_order_price) + rubric[m.end(2):]
    for idx in reversed(to_remove):
        rubrics.pop(idx)
    if single_product_orders:
        to_remove_single: list[int] = []
        for idx, rubric in enumerate(rubrics):
            if isinstance(rubric, str) and _RUBRIC_PRICE_RE.search(rubric):
                to_remove_single.append(idx)
        for idx in reversed(to_remove_single):
            rubrics.pop(idx)


_SPEC_KEYWORDS: dict[str, list[str]] = {
    "spice": ["不辣", "微辣", "中辣", "特辣", "重辣"],
    "temperature": ["热", "去冰", "少冰", "冰", "温", "常温"],
    "sugar": ["无糖", "少糖", "半糖", "标准糖", "全糖"],
    "size": ["小杯", "中杯", "大杯", "超大杯", "小份", "大份"],
    "base": ["粿条", "米粉", "细面", "粗面", "手工面"],
}

_SPEC_RE = re.compile(r"商品?规格应选择(.{1,12})")

_DIET_CONFLICTS: dict[str, set[str]] = {
    "忌辣": {"中辣", "特辣", "重辣"},
    "忌重辣": {"特辣", "重辣"},
    "忌油炸": set(),
    "忌生冷": {"冰", "去冰", "少冰"},
}


def _extract_spec_from_instructions(instructions: str) -> dict[str, str]:
    """Extract explicit spec preferences from instructions text."""
    found: dict[str, str] = {}
    if not isinstance(instructions, str):
        return found
    for group, keywords in _SPEC_KEYWORDS.items():
        for kw in keywords:
            if kw in instructions:
                found[group] = kw
                break
    return found


def _spec_group(value: str) -> str | None:
    """Which spec group does a value belong to?"""
    for group, keywords in _SPEC_KEYWORDS.items():
        if value in keywords:
            return group
    return None


def _fix_spec_rubric_instruction_conflict(task: dict[str, Any]) -> None:
    """If rubric spec contradicts instructions, align rubric to instructions."""
    instructions = task.get("instructions") or ""
    inst_specs = _extract_spec_from_instructions(instructions)
    if not inst_specs:
        return
    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    rubrics = criteria.get("overall_rubrics")
    if not isinstance(rubrics, list):
        return
    for idx, rubric in enumerate(rubrics):
        if not isinstance(rubric, str):
            continue
        m = _SPEC_RE.search(rubric)
        if not m:
            continue
        rubric_spec = m.group(1).strip()
        group = _spec_group(rubric_spec)
        if group and group in inst_specs and inst_specs[group] != rubric_spec:
            new_spec = inst_specs[group]
            rubrics[idx] = rubric[:m.start(1)] + new_spec + rubric[m.end(1):]
            _update_expected_order_attributes(criteria, rubric_spec, new_spec)


def _fix_spec_rubric_profile_conflict(task: dict[str, Any]) -> None:
    """If rubric spec conflicts with user diet restrictions, fix it."""
    profile = (task.get("user_scenario") or {}).get("user_profile") or {}
    diet = profile.get("饮食禁忌") or ""
    if not diet or diet == "无禁忌":
        return
    forbidden: set[str] = set()
    for restriction, blocked in _DIET_CONFLICTS.items():
        if restriction in diet:
            forbidden |= blocked
    if not forbidden:
        return
    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    rubrics = criteria.get("overall_rubrics")
    if not isinstance(rubrics, list):
        return
    for idx, rubric in enumerate(rubrics):
        if not isinstance(rubric, str):
            continue
        m = _SPEC_RE.search(rubric)
        if not m:
            continue
        rubric_spec = m.group(1).strip()
        if rubric_spec in forbidden:
            group = _spec_group(rubric_spec)
            if group:
                safe = [kw for kw in _SPEC_KEYWORDS[group] if kw not in forbidden]
                if safe:
                    new_spec = safe[0]
                    rubrics[idx] = rubric[:m.start(1)] + new_spec + rubric[m.end(1):]
                    _update_expected_order_attributes(criteria, rubric_spec, new_spec)


def _update_expected_order_attributes(
    criteria: dict[str, Any], old_spec: str, new_spec: str,
) -> None:
    """Sync expected_order product attributes when rubric spec changes."""
    for state in criteria.get("expected_states") or []:
        for order in state.get("required_orders") or []:
            if not isinstance(order, dict):
                continue
            for product in order.get("products") or []:
                if not isinstance(product, dict):
                    continue
                attrs = product.get("attributes")
                if isinstance(attrs, str) and old_spec in attrs:
                    product["attributes"] = attrs.replace(old_spec, new_spec)


_PRODUCT_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    "甜品": ["甜品", "蛋糕", "布丁", "冰淇淋", "慕斯", "提拉米苏", "麻薯", "芋圆", "双皮奶", "杨枝甘露"],
    "饮品": ["茶", "咖啡", "奶茶", "果茶", "柠檬", "果汁", "豆浆", "酸梅汤", "可乐", "雪碧", "饮"],
    "粥": ["粥"],
    "面食": ["面", "粉", "米线", "螺蛳粉", "拉面", "刀削面"],
    "烧烤": ["烧烤", "烤串", "烤肉", "烤鱼", "烤羊", "烤鸡"],
    "火锅": ["火锅", "寿喜锅", "麻辣烫", "冒菜"],
    "沙拉": ["沙拉", "轻食"],
}


def _env_has_product_category(task: dict[str, Any], category: str) -> bool:
    """Check if any store in the environment has products matching the category."""
    keywords = _PRODUCT_CATEGORY_KEYWORDS.get(category, [category])
    stores = (task.get("environment") or {}).get("stores") or {}
    for store in stores.values():
        for product in store.get("products") or []:
            name = product.get("name") or ""
            tags = " ".join(product.get("tags") or [])
            text = f"{name} {tags}"
            if any(kw in text for kw in keywords):
                return True
    return False


def _extract_rubric_product_category(rubric: str) -> str | None:
    """Extract the product category a rubric demands, if any."""
    if not isinstance(rubric, str):
        return None
    if "应包含" not in rubric and "应为" not in rubric:
        return None
    for category, keywords in _PRODUCT_CATEGORY_KEYWORDS.items():
        if any(kw in rubric for kw in keywords):
            return category
    return None


def _remove_ungrounded_product_rubrics(task: dict[str, Any]) -> None:
    """Remove rubrics that demand a product category not present in env.stores.

    When the LLM generates a rubric like "订单应包含甜品类菜品" but the environment
    has no dessert shops, the task is unsolvable. Rather than letting it through
    (guaranteed reward=0), remove the ungrounded rubric. If removal leaves fewer
    than 3 rubrics, the task should be rejected upstream by the min-rubric gate.
    """
    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    rubrics = criteria.get("overall_rubrics")
    if not isinstance(rubrics, list):
        return

    to_remove: list[int] = []
    for idx, rubric in enumerate(rubrics):
        category = _extract_rubric_product_category(rubric)
        if category and not _env_has_product_category(task, category):
            to_remove.append(idx)

    for idx in reversed(to_remove):
        rubrics.pop(idx)

    # Sync state_rubrics
    if to_remove:
        for state in criteria.get("expected_states") or []:
            if isinstance(state, dict) and isinstance(state.get("state_rubrics"), list):
                state["state_rubrics"] = list(rubrics)


_NOTE_RUBRIC_RE = re.compile(r"备注.*?(?:包含|应包含|应当包含|需包含|添加|应备注)(.*)")


def _extract_note_demand(rubric: str) -> str | None:
    """Extract the demanded note content from a note rubric."""
    if not isinstance(rubric, str) or "备注" not in rubric:
        return None
    m = _NOTE_RUBRIC_RE.search(rubric)
    if m:
        return m.group(1).strip().rstrip("。，,、")
    return None


def _note_demand_in_instructions(demand: str, instructions: str) -> bool:
    """Check if the note demand has grounding in instructions.

    Strategy: extract meaningful content words (>=2 chars) from the demand,
    strip common suffixes like '相关要求'/'的要求', and check if at least half
    of the core words appear in instructions.
    """
    if not demand or not instructions:
        return False
    # Strip meta suffixes that don't carry content
    cleaned = re.sub(r"(相关|的)?(要求|内容|说明|信息)$", "", demand).strip()
    cleaned = re.sub(r"^(必须|需要|应该|应当)", "", cleaned).strip()
    # Split into atomic content words
    atoms = [a.strip() for a in re.split(r"[，,、及和或与\s]+", cleaned) if len(a.strip()) >= 2]
    if not atoms:
        return cleaned in instructions or demand in instructions
    # For each atom, check if it or its core (without 忌/不要/别 prefix) appears
    # Also try splitting long atoms into 2-char substrings for fuzzy match
    matched = 0
    for a in atoms:
        core = re.sub(r"^(忌|不要|别|不放|不加|要|不能)", "", a)
        if a in instructions or (core and len(core) >= 2 and core in instructions):
            matched += 1
        elif len(a) >= 4:
            # Try matching sub-phrases (sliding window of 2 chars)
            sub_matched = sum(1 for i in range(len(a) - 1) if a[i:i+2] in instructions)
            if sub_matched >= len(a) // 2:
                matched += 1
    return matched >= max(1, len(atoms) * 0.5)


def _remove_ungrounded_note_rubrics(task: dict[str, Any]) -> None:
    """Remove note rubrics whose demanded content is not mentioned in instructions.

    The synthesis prompt requires: "rubrics中如果包含'备注'类要求，该备注内容必须在
    instructions中有明确对应". LLM sometimes violates this, generating note rubrics
    that demand content the agent cannot know (only visible in user_goal/profile).
    This deterministic gate enforces the rule.
    """
    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    rubrics = criteria.get("overall_rubrics")
    if not isinstance(rubrics, list):
        return
    instructions = task.get("instructions") or ""

    to_remove: list[int] = []
    for idx, rubric in enumerate(rubrics):
        demand = _extract_note_demand(rubric)
        if demand is None:
            continue
        if not _note_demand_in_instructions(demand, instructions):
            to_remove.append(idx)

    for idx in reversed(to_remove):
        rubrics.pop(idx)

    if to_remove:
        for state in criteria.get("expected_states") or []:
            if isinstance(state, dict) and isinstance(state.get("state_rubrics"), list):
                state["state_rubrics"] = list(rubrics)


_THIRD_PARTY_ANCHORS = {"third_party_home", "hotel", "third_party_place"}
_VAGUE_ADDRESS_TAILS = (
    "朋友家", "他家", "她家", "客户处",
    "市中心", "解放碑",
)
_GENERIC_HOTEL_PHRASES = (
    "市中心酒店", "市中心宾馆", "朋友入住的酒店", "朋友的酒店",
    "入住的酒店", "住的酒店", "那个酒店", "那家酒店",
)
_HOTEL_TAILS = ("酒店", "宾馆", "饭店", "民宿", "客栈")
_PARTNER_RECIPIENTS = {"男朋友", "女朋友", "伴侣", "老公", "老婆", "丈夫", "妻子", "配偶"}
_COHABIT_KEYWORDS = ("同居", "同住", "已婚", "婚后")
_STREET_MARKERS = (
    "路", "街", "号", "院", "小区", "广场", "楼", "苑", "园", "弄", "巷",
    "大道", "村", "公寓", "花园", "新村", "车辆段", "老街", "写字楼",
    "大厦", "胡同", "里",
    # Proper-name hotel/inn tails — concrete enough to anchor an address.
    "酒店", "宾馆", "饭店", "民宿", "客栈",
)
_PROVINCE_RE = re.compile(r"^[一-鿿]{2,4}省")
_CITY_RE = re.compile(r"^[一-鿿]{2,4}市")
_DISTRICT_RE = re.compile(r"^[一-鿿]{2,4}(区|县)")


def _address_local_part(addr: str) -> str:
    s = _PROVINCE_RE.sub("", addr or "")
    s = _CITY_RE.sub("", s)
    s = _DISTRICT_RE.sub("", s)
    return s.strip()


def _has_street_marker(local: str) -> bool:
    return any(m in local for m in _STREET_MARKERS)


def _address_fragments(local: str) -> list[str]:
    out: set[str] = set()
    if local:
        out.add(local)
        for m in _STREET_MARKERS:
            i = 0
            while True:
                j = local.find(m, i)
                if j < 0:
                    break
                start = max(0, j - 3)
                end = min(len(local), j + len(m) + 1)
                out.add(local[start:end])
                i = j + 1
    return [t for t in out if len(t) >= 3]


def _instruction_carries_address(instr: str, addr: str) -> bool:
    """Did the instruction text already include any concrete fragment of `addr`?"""
    if not instr or not addr:
        return False
    local = _address_local_part(addr)
    if not _has_street_marker(local):
        # Gold itself is vague (district-level only) → can never be carried meaningfully.
        return False
    return any(tok in instr for tok in _address_fragments(local))


def _gold_address_is_vague(addr: str) -> bool:
    """Is the expected/scenario address itself too vague to be a unique target?

    Vague when:
      - empty, or only province/city/district level (no street marker), or
      - the local part exactly matches a generic hotel phrase (市中心酒店/朋友入住的酒店/...), or
      - it ends with a hotel tail (酒店/宾馆/...) AND has neither digits nor a street marker
        before the tail, e.g. ``福州朋友入住的酒店`` is vague but ``天鹅湖大酒店`` and
        ``南昌喜来登酒店`` are concrete (proper names act as the anchor).
    """
    if not addr:
        return True
    local = _address_local_part(addr)
    if not local:
        return True
    # Generic hotel phrase as the entire local part — never a unique target.
    if any(local == phrase or local.endswith(phrase) and len(local) <= len(phrase) + 4
           for phrase in _GENERIC_HOTEL_PHRASES):
        return True
    # Hotel-tail addresses: accept when the prefix carries a proper name (>=3
    # non-direction chars before the tail), reject when prefix is empty/generic.
    for tail in _HOTEL_TAILS:
        if local.endswith(tail):
            prefix = local[: -len(tail)]
            if not prefix or prefix in {"市中心", "朋友", "朋友入住的"}:
                return True
            return False  # proper-name hotel — concrete enough
    if not _has_street_marker(local):
        return True
    if any(local.endswith(tail) for tail in _VAGUE_ADDRESS_TAILS) and not any(
        ch.isdigit() for ch in local
    ):
        return True
    return False


def _third_party_target(task: dict[str, Any]) -> dict[str, Any] | None:
    targets = (task.get("user_goal") or {}).get("delivery_context", {}).get(
        "address_targets"
    ) or []
    for t in targets:
        if isinstance(t, dict) and t.get("anchor") in _THIRD_PARTY_ANCHORS:
            return t
    # Fall back: scan expected_orders for a location not equal to user home/work.
    profile = (task.get("user_scenario") or {}).get("user_profile") or {}
    user_addrs = {
        (profile.get("家庭住址") or "").strip(),
        (profile.get("工作地址") or "").strip(),
    }
    user_addrs.discard("")
    criteria = task.get("evaluation_criteria") or {}
    for state in criteria.get("expected_states") or []:
        if not isinstance(state, dict):
            continue
        for order in state.get("required_orders") or []:
            loc = (order.get("location") or {}) if isinstance(order, dict) else {}
            addr = (loc.get("address") or "").strip()
            if addr and addr not in user_addrs:
                return {
                    "anchor": "third_party_place",
                    "location": loc,
                    "recipient": "",
                    "label": "",
                }
    return None


def _persona_partner_cohabit_conflict(
    task: dict[str, Any], target: dict[str, Any]
) -> bool:
    """User profile says couple is 同居/同住 but a partner third-party address is set.

    Use exact-match against the recipient label (no substring fallback) so that
    second-degree relations like "老婆的同事" don't get misclassified as the
    user's partner.
    """
    profile = (task.get("user_scenario") or {}).get("user_profile") or {}
    family = profile.get("家庭情况") or ""
    if not any(kw in family for kw in _COHABIT_KEYWORDS):
        return False
    recipient = (target.get("recipient") or "").strip()
    if recipient in _PARTNER_RECIPIENTS:
        return True
    label = (target.get("label") or "").strip()
    # Label like "男朋友家" / "老公家" — exact match on the relationship + 家.
    for partner in _PARTNER_RECIPIENTS:
        if label == partner + "家" or label == partner:
            return True
    return False


def _embed_address_in_instructions(instr: str, addr: str) -> str:
    """Append a concrete-address phrase before the trailing punctuation."""
    suffix = f"配送地址写{addr}就行。"
    if not instr:
        return suffix
    base = instr.rstrip()
    if base.endswith(("。", "！", "？", ".", "!", "?")):
        return base + suffix
    return base + "。" + suffix


def _transpose_third_party_address_into_instructions(task: dict[str, Any]) -> None:
    """For single_third_party / third-party-anchored tasks: ensure the concrete
    address is in instructions (matching official benchmark style — the agent
    cannot read user_goal/expected, and ``get_user_historical_behaviors`` only
    exposes the user's own home/work). When gold is itself vague, mark the task
    rejected so the batch filter drops it.
    """
    if task.get("domain") != "delivery":
        return
    target = _third_party_target(task)
    if not target:
        return
    addr = (target.get("location") or {}).get("address") or ""
    instr = task.get("instructions") or ""

    # Persona conflict: 同居 partner cannot also be a "third-party home" recipient.
    if _persona_partner_cohabit_conflict(task, target):
        task.setdefault("_synth_issues", []).append(
            "third_party_partner_cohabit_conflict"
        )
        task["_synth_rejected"] = True
        return

    # Gold itself too vague to teach a unique address — cannot fix from instruction side.
    if not addr or _gold_address_is_vague(addr):
        task.setdefault("_synth_issues", []).append(
            "third_party_address_vague_gold"
        )
        task["_synth_rejected"] = True
        return

    if _instruction_carries_address(instr, addr):
        return  # already grounded

    task["instructions"] = _embed_address_in_instructions(instr, addr)
    task.setdefault("_synth_issues", []).append("third_party_address_transposed")


# ---------------------------------------------------------------------------
# Time-window slack: keep deadline ≥ expected_delivery_time + MIN_SLACK_MINUTES
# ---------------------------------------------------------------------------
_MIN_DEADLINE_SLACK_MIN = 5
_RUBRIC_CLOCK_RE = re.compile(r"(\d{1,2})[点:：](\d{1,2})\s*分?[^0-9]{0,4}(之前|前)")
_RUBRIC_HOUR_ONLY_RE = re.compile(r"(\d{1,2})点[^0-9]{0,4}(之前|前)")
_RUBRIC_HALF_RE = re.compile(r"(\d{1,2})点半[^0-9]{0,4}(之前|前)")
_RUBRIC_LEFTRIGHT_RE = re.compile(r"((?P<h>\d{1,2})[点:：](?P<m>\d{1,2})\s*分?)\s*左右")


def _parse_rubric_clock(text: str) -> int | None:
    m = _RUBRIC_HALF_RE.search(text)
    if m:
        return int(m.group(1)) * 60 + 30
    m = _RUBRIC_CLOCK_RE.search(text)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    m = _RUBRIC_HOUR_ONLY_RE.search(text)
    if m:
        return int(m.group(1)) * 60
    return None


def _enforce_time_window_slack(task: dict[str, Any]) -> None:
    """For each absolute-clock deadline rubric, ensure the corresponding expected
    delivery_time is at least MIN_SLACK_MINUTES earlier than the deadline.

    NOTE: We deliberately do NOT rewrite "X点Y分左右" → "X点Y分前". The official
    benchmark uses "左右" as a fuzzy soft target on ~half of all delivery rubrics,
    and the evaluator scores it leniently. Only the slack repair runs here, on
    rubric phrasings that already use 前/之前 / 之内 / 分钟内.
    """
    from datetime import datetime

    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    states = criteria.get("expected_states") or []
    overall = criteria.get("overall_rubrics") if isinstance(criteria.get("overall_rubrics"), list) else []
    if not states:
        return
    state0 = states[0] if isinstance(states[0], dict) else {}
    new_orders = [
        o for o in (state0.get("required_orders") or [])
        if isinstance(o, dict) and o.get("status") != "cancelled"
    ]
    if not new_orders:
        return

    rubric_pool = list(overall)
    for st in states:
        if isinstance(st, dict):
            rubric_pool.extend(st.get("state_rubrics") or [])

    from .task import _order_index_for_rubric  # type: ignore

    for r in rubric_pool:
        if not isinstance(r, str):
            continue
        # Only operate on hard-deadline phrasings, not fuzzy "X点Y分左右".
        if "前" not in r and "之前" not in r:
            continue
        # Skip rubrics whose deadline is an explicit ISO timestamp; those are
        # already aligned by the synthesizer and the regex below would
        # mis-parse the trailing seconds. Match both `T` and whitespace separators.
        if re.search(r"\d{4}-\d{2}-\d{2}[T\s]+\d{2}:\d{2}:\d{2}", r):
            continue
        clock = _parse_rubric_clock(r)
        if clock is None or clock < 1:
            continue
        idx = _order_index_for_rubric(r)
        targets = (
            [new_orders[idx]] if (idx is not None and idx < len(new_orders)) else new_orders
        )
        for o in targets:
            dt_str = o.get("delivery_time")
            ct_str = o.get("create_time")
            if not dt_str or not ct_str:
                continue
            try:
                dt = datetime.strptime(dt_str, "%Y-%m-%d %H:%M:%S")
                ct = datetime.strptime(ct_str, "%Y-%m-%d %H:%M:%S")
            except (ValueError, TypeError):
                continue
            deadline_minutes = clock
            dt_minutes = dt.hour * 60 + dt.minute
            if deadline_minutes - dt_minutes < _MIN_DEADLINE_SLACK_MIN:
                target_minutes = max(0, deadline_minutes - _MIN_DEADLINE_SLACK_MIN)
                new_dt = dt.replace(
                    hour=target_minutes // 60,
                    minute=target_minutes % 60,
                    second=0,
                )
                if new_dt > ct:
                    o["delivery_time"] = new_dt.strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Note vs attribute spice consistency (drop self-violating note rubrics)
# ---------------------------------------------------------------------------
_SPICE_LEVELS = ("不辣", "微辣", "中辣", "特辣", "重辣", "超辣")
_SPICE_NEGATIVE_STRICT = ("不辣", "少辣")
_SPICE_MILD = ("微辣",)
_SPICE_POSITIVE = ("中辣", "特辣", "重辣", "超辣", "辣一点", "辣点", "要辣", "更辣")


def _enforce_note_attribute_spice_consistency(task: dict[str, Any]) -> None:
    """Drop rubrics where the expected note demands one spice direction while the
    expected product attributes choose the opposite (the 0236 failure mode).

    Conflict definition (treats 微辣 as a distinct mid level so "微辣即可 + 不辣"
    is also caught):
      - note positive (`辣一点/中辣/...`) but attribute = 不辣 / 少辣 / 微辣 → conflict.
      - note strict-negative (不辣/少辣) but attribute ∈ 中辣/特辣/重辣/超辣 → conflict.
      - note 微辣 + attribute 不辣 (or vice versa) → conflict (silent attribute swap).
    """
    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    states = criteria.get("expected_states") or []
    if not states:
        return
    overall = criteria.get("overall_rubrics") if isinstance(criteria.get("overall_rubrics"), list) else []

    conflict = False
    for st in states:
        if not isinstance(st, dict):
            continue
        for order in st.get("required_orders") or []:
            if not isinstance(order, dict):
                continue
            note = (order.get("note") or "")
            note_pos = any(kw in note for kw in _SPICE_POSITIVE)
            note_strict_neg = (
                any(kw in note for kw in _SPICE_NEGATIVE_STRICT) and not note_pos
            )
            note_mild = any(kw in note for kw in _SPICE_MILD) and not note_pos
            for product in order.get("products") or []:
                if not isinstance(product, dict):
                    continue
                attr = product.get("attributes") or ""
                attr_str = attr if isinstance(attr, str) else " ".join(str(x) for x in attr)
                attr_strict_neg = "不辣" in attr_str or "少辣" in attr_str
                attr_mild = "微辣" in attr_str
                attr_pos = any(lvl in attr_str for lvl in ("中辣", "特辣", "重辣", "超辣"))
                if (note_pos and (attr_strict_neg or attr_mild)) or \
                   (note_strict_neg and (attr_pos or attr_mild)) or \
                   (note_mild and (attr_strict_neg or attr_pos)):
                    conflict = True
                    if note_pos and (attr_strict_neg or attr_mild):
                        order["note"] = re.sub(
                            "|".join(_SPICE_POSITIVE), "", note,
                        ).strip("，, 。.")
                    if note_strict_neg and (attr_pos or attr_mild):
                        product["attributes"] = "不辣"
                    if note_mild and (attr_strict_neg or attr_pos):
                        product["attributes"] = "微辣"

    if conflict:
        instructions = task.get("instructions") or ""
        if not any(lvl in instructions for lvl in _SPICE_LEVELS):
            keep = []
            for r in overall:
                if isinstance(r, str) and (
                    ("辣度应" in r or "规格应选择" in r)
                    and any(lvl in r for lvl in _SPICE_LEVELS)
                ):
                    continue
                keep.append(r)
            criteria["overall_rubrics"] = keep
            for st in states:
                if isinstance(st, dict) and isinstance(st.get("state_rubrics"), list):
                    st["state_rubrics"] = list(keep)


# v7 ETA phrasing-mode gate. Each task carries `_synth_time_phrasing` set by
# the synthesizer (around / window / after / before / minutes_within). The
# rubrics LLM is supposed to honor it; if the rubric text or the expected
# delivery_time disagrees, hard-reject the task — trying to repair is
# fabrication and would defeat the whole point of the targeted-data effort.
_TIME_PHRASING_PATTERNS: dict[str, re.Pattern[str]] = {
    "around":         re.compile(r"\d{1,2}\s*[点:：]\s*\d{0,2}\s*分?\s*左右"),
    "window":         re.compile(r"\d{1,2}\s*[点:：]\s*\d{0,2}\s*分?\s*[到至-]\s*\d{1,2}\s*[点:：]\s*\d{0,2}"),
    "after":          re.compile(r"\d{1,2}\s*[点:：]\s*\d{0,2}\s*分?\s*(之后|后(?!到)|起|以后)"),
    "before":         re.compile(r"\d{1,2}\s*[点:：]\s*\d{0,2}\s*分?\s*(之前|前(?![一二三四五六七八九十0-9])|以前)"),
    "minutes_within": re.compile(r"\d{1,3}\s*分钟\s*[以之]?\s*内"),
}


def _enforce_time_phrasing_mode(task: dict[str, Any]) -> None:
    mode = task.get("_synth_time_phrasing")
    if not isinstance(mode, str) or mode in ("any", ""):
        return
    pattern = _TIME_PHRASING_PATTERNS.get(mode)
    if pattern is None:
        return
    criteria = task.get("evaluation_criteria")
    if not isinstance(criteria, dict):
        return
    rubrics = criteria.get("overall_rubrics") or []
    rubric_blob = " ".join(r for r in rubrics if isinstance(r, str))
    # Time-rubric must literally match the requested phrasing pattern.
    if not pattern.search(rubric_blob):
        task["_synth_rejected"] = True
        task.setdefault("_synth_issues", []).append(
            f"time_phrasing={mode}: rubric does not contain required phrasing pattern"
        )
        return
    # No competing patterns from a different ETA mode (e.g. mode=around but the
    # rubric also writes "X 点之前" — that confuses both judge and downstream
    # SFT, so reject).
    for other_mode, other_pat in _TIME_PHRASING_PATTERNS.items():
        if other_mode == mode:
            continue
        if mode in ("around", "window", "after") and other_mode == "before":
            if other_pat.search(rubric_blob):
                task["_synth_rejected"] = True
                task.setdefault("_synth_issues", []).append(
                    f"time_phrasing={mode}: rubric also contains conflicting 'before' phrasing"
                )
                return


POSTPROCESS_PIPELINE: tuple[Any, ...] = (
    _normalize_environment_stores_stage,
    _normalize_order_attribute_lists_stage,
    _fix_spec_rubric_instruction_conflict,
    _fix_spec_rubric_profile_conflict,
    _fix_rubric_price_consistency,
    _fix_score_rubric_reachability_and_transpose,
    _apply_cancel_and_time_fixes_all_paths,
    _remove_ungrounded_product_rubrics,
    _remove_ungrounded_note_rubrics,
    _transpose_third_party_address_into_instructions,
    _enforce_time_window_slack,
    _enforce_note_attribute_spice_consistency,
    _enforce_time_phrasing_mode,
)


def postprocess_delivery_task(task: dict[str, Any]) -> dict[str, Any]:
    """Run the ordered ``POSTPROCESS_PIPELINE`` over a deep copy of a delivery task."""
    if task.get("domain") != "delivery":
        return task
    out = copy.deepcopy(task)
    for stage in POSTPROCESS_PIPELINE:
        stage(out)
    return out


def postprocess_delivery_tasks(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply postprocess + drop tasks marked rejected by deterministic gates."""
    cleaned: list[dict[str, Any]] = []
    for t in tasks:
        out = postprocess_delivery_task(t)
        if out.get("_synth_rejected"):
            continue
        # Strip internal markers from kept tasks before persisting.
        out.pop("_synth_issues", None)
        out.pop("_synth_rejected", None)
        out.pop("_synth_time_phrasing", None)
        cleaned.append(out)
    return cleaned
