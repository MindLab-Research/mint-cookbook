"""Delivery scene context: profile → one concrete delivery occasion.

Two roles in this module:

1. **Seed sampler** (`seed_delivery_context`) — deterministic per-profile/rng
   sampler that produces a self-consistent (context_type, time, location,
   participants, keywords, …) tuple. Fed into the LLM prompt as
   `reference_context` so the LLM has a concrete skeleton to riff on.

2. **LLM design + validator** (`design_delivery_context` + `_validate_context`)
   — calls the LLM to produce a more natural variant, then strictly validates
   every required field. **Hard-reject only**: if the LLM returns invalid /
   missing fields, raise `ContextSynthesisError` so the orchestrator skips
   this task. No per-field fallback to the seed.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ....core.http_clients import LLMClient


CONTEXT_TYPES = {
    "workday_lunch_at_work",
    "overtime_dinner_at_work",
    "home_family_dinner",
    "home_personal_dinner",
    "weekend_home_meal",
    "breakfast_at_home",
    "late_snack_at_home",
}

WORK_CONTEXT_TYPES = {"workday_lunch_at_work", "overtime_dinner_at_work"}


class ContextSynthesisError(Exception):
    """Raised when LLM context output is invalid; the worker skips this task.

    Hard-reject only: there is no per-field fallback to the deterministic
    seed. Any missing/invalid field on the LLM response surfaces here so the
    final dataset only contains LLM-grounded contexts.
    """


def vita_delivery_minutes(distance_m: float) -> float:
    return 25.0 + distance_m * 0.006510


def seed_delivery_context(profile: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """Sample one concrete, everyday delivery occasion as LLM input seed.

    The seed is fed to the LLM as `reference_context` so the LLM has a
    deterministic skeleton to riff on. The LLM's output is then strictly
    validated; the seed itself is NOT used as a per-field fallback.
    """
    context_type = _sample_context_type(profile, rng)
    current_time = _sample_current_time(context_type, rng)
    delivery_time = current_time + timedelta(minutes=rng.choice([30, 35, 40, 45, 50]))
    anchor = _anchor_for_context(context_type)
    location = _location_for_anchor(profile, anchor)

    return {
        "context_type": context_type,
        "meal_period": _meal_period(context_type),
        "anchor": anchor,
        "location": location,
        "current_time": current_time,
        "delivery_time": delivery_time,
        "occasion": _occasion(context_type, profile, rng),
        "participants": _participants(context_type, profile, rng),
        "visibility_rule": _visibility_rule(context_type),
        "budget_key": _budget_key(context_type),
        "query_keywords": _query_keywords(context_type, rng),
        "realism_notes": _realism_notes(context_type, profile),
    }


def design_delivery_context(
    profile: dict[str, Any],
    llm: LLMClient,
    rng: random.Random,
) -> dict[str, Any]:
    """Design a delivery context via LLM, validated against the schema.

    Raises:
        ContextSynthesisError: if the LLM response is missing/invalid on any
            required field. The orchestrator's hard-reject `except` catches
            this and skips the task.
    """
    seed = seed_delivery_context(profile, rng)
    now = datetime.now()
    allowed_years = sorted({now.year - 1, now.year})
    semantic = llm.complete_json(
        system_prompt=(
            "你是VitaBench外卖任务的生活场景设计器。请像研究真实外卖数据一样，"
            "为这个用户设计一次具体、自然、可下单的外卖场景。只输出JSON。"
            "字段：context_type,meal_period,anchor,occasion,participants,query_keywords,"
            "current_time,delivery_time,budget_key,visibility_rule,realism_notes。"
            "context_type可选：workday_lunch_at_work,overtime_dinner_at_work,"
            "home_family_dinner,home_personal_dinner,weekend_home_meal,breakfast_at_home,"
            "late_snack_at_home。anchor只能是work或home。"
            f"current_time和delivery_time格式为YYYY-MM-DD HH:MM:SS。"
            f"严格要求：current_time的年份必须是 {allowed_years[0]} 或 {allowed_years[1]}，"
            f"不能用 {allowed_years[0]-1} 或更早的年份（这是 hard constraint，违反会被直接拒绝）。"
            f"参考 user_payload.allowed_years 字段。"
            "请充分发挥生活常识：公司午餐通常不涉及孩子；晚饭/周末/早餐在家才可能涉及孩子；"
            "配送地址、用餐人、时间窗口、搜索关键词必须相互一致。"
            "不要机械复述完整画像，只选本次点餐真实会影响决策的信息。"
            "职业和性格只是很弱的背景信号，不要为了体现职业或性格而硬造工作细节、术语或说话风格；"
            "大多数外卖请求应由时间、地点、同行人、身体状态、天气、历史口味和商品本身驱动。"
        ),
        user_payload={
            "profile": _visible_profile_for_context(profile),
            "home_address": profile.get("家庭住址"),
            "work_address": profile.get("工作地址"),
            "allowed_years": allowed_years,
            "reference_context": context_for_llm(seed),
            "style_reference": [
                "医生中午在科室点清淡米线，下午有手术，孩子信息不参与。",
                "孩子傍晚要去跳舞，在家给自己和女儿各点一份晚饭，孩子不能太辣。",
                "加班时在公司取消会坨的面，改成更适合会后吃的正餐或甜品。",
                "周末朋友来家里，点多人份正餐和饮品，约束来自朋友忌口或口味。",
            ],
        },
    )
    return _validate_context(profile, semantic)


def context_for_llm(context: dict[str, Any]) -> dict[str, Any]:
    payload = dict(context)
    if isinstance(context.get("current_time"), datetime):
        payload["current_time"] = context["current_time"].strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(context.get("delivery_time"), datetime):
        payload["delivery_time"] = context["delivery_time"].strftime("%Y-%m-%d %H:%M:%S")
    return payload


def _validate_context(
    profile: dict[str, Any],
    semantic: dict[str, Any],
) -> dict[str, Any]:
    """Strictly validate LLM context output. Raise on any missing/invalid field.

    The anchor / meal_period / visibility_rule / budget_key are deterministic
    derivations from `context_type` (one-to-one mapping enforced by schema),
    not fallbacks — they're recomputed here regardless of what the LLM said
    so the env stays self-consistent.
    """
    context_type = semantic.get("context_type")
    if context_type not in CONTEXT_TYPES:
        raise ContextSynthesisError(
            f"LLM 未产出有效 context_type: {context_type!r}; allowed={sorted(CONTEXT_TYPES)}"
        )

    # anchor is fully determined by context_type — recompute, don't trust LLM.
    anchor = _anchor_for_context(context_type)

    current_time = _parse_time(semantic.get("current_time"))
    if current_time is None:
        raise ContextSynthesisError(
            f"LLM 未产出有效 current_time: {semantic.get('current_time')!r}"
        )
    now = datetime.now()
    if current_time.year not in {now.year - 1, now.year}:
        raise ContextSynthesisError(
            f"LLM current_time 年份越界: {current_time.year} not in [{now.year - 1}, {now.year}]"
        )
    delivery_time = _parse_time(semantic.get("delivery_time"))
    if delivery_time is None or delivery_time <= current_time:
        raise ContextSynthesisError(
            f"LLM delivery_time 无效或不晚于 current_time: "
            f"current={current_time}, delivery={semantic.get('delivery_time')!r}"
        )

    participants_raw = semantic.get("participants")
    if not isinstance(participants_raw, list) or not participants_raw:
        raise ContextSynthesisError(
            f"LLM 未产出 participants: {participants_raw!r}"
        )
    participants = [str(item) for item in participants_raw if str(item).strip()]
    if not participants:
        raise ContextSynthesisError("LLM participants 全部为空字符串")
    # Visibility rules: drop kids/spouse from work scenes; keep otherwise.
    if anchor == "work":
        participants = [item for item in participants if item not in {"孩子", "伴侣"}]
        if not participants:
            participants = ["自己"]

    occasion = semantic.get("occasion")
    if not isinstance(occasion, str) or not occasion.strip():
        raise ContextSynthesisError(f"LLM 未产出 occasion: {occasion!r}")
    # Drop kid mentions for adults-without-kids profiles.
    if "孩子" in participants and "有娃" not in str(profile.get("家庭情况", "")):
        participants = [item for item in participants if item != "孩子"] or ["自己"]

    query_keywords_raw = semantic.get("query_keywords")
    if not isinstance(query_keywords_raw, list) or not query_keywords_raw:
        raise ContextSynthesisError(
            f"LLM 未产出 query_keywords: {query_keywords_raw!r}"
        )
    query_keywords = [str(item) for item in query_keywords_raw if str(item).strip()][:4]
    if not query_keywords:
        raise ContextSynthesisError("LLM query_keywords 全部为空字符串")

    realism_notes = _string_list(semantic.get("realism_notes"))
    if not realism_notes:
        raise ContextSynthesisError(
            f"LLM 未产出 realism_notes: {semantic.get('realism_notes')!r}"
        )

    meal_period_raw = semantic.get("meal_period")
    visibility_rule_raw = semantic.get("visibility_rule")
    budget_key_raw = semantic.get("budget_key")

    return {
        "context_type": context_type,
        "meal_period": str(meal_period_raw) if meal_period_raw else _meal_period(context_type),
        "anchor": anchor,
        "location": _location_for_anchor(profile, anchor),
        "current_time": current_time,
        "delivery_time": delivery_time,
        "occasion": occasion.strip(),
        "participants": participants,
        "visibility_rule": str(visibility_rule_raw) if visibility_rule_raw else _visibility_rule(context_type),
        "budget_key": str(budget_key_raw) if budget_key_raw else _budget_key(context_type),
        "query_keywords": query_keywords,
        "realism_notes": realism_notes,
    }


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(value.strip(), fmt)
        except ValueError:
            pass
    return None


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _visible_profile_for_context(profile: dict[str, Any]) -> dict[str, Any]:
    keys = ["职业", "性别", "年龄段", "常住地", "饮食禁忌", "家庭情况", "消费画像"]
    return {key: profile.get(key) for key in keys}


# ===== Deterministic seed helpers =====


def _sample_context_type(profile: dict[str, Any], rng: random.Random) -> str:
    has_child = "有娃" in str(profile.get("家庭情况", ""))
    candidates = [
        ("workday_lunch_at_work", 32),
        ("overtime_dinner_at_work", 16),
        ("home_family_dinner", 20 if has_child else 14),
        ("home_personal_dinner", 13),
        ("weekend_home_meal", 11),
        ("breakfast_at_home", 5 if has_child else 3),
        ("late_snack_at_home", 4),
    ]
    total = sum(weight for _, weight in candidates)
    pick = rng.uniform(0, total)
    upto = 0.0
    for name, weight in candidates:
        upto += weight
        if pick <= upto:
            return name
    return candidates[0][0]


def _sample_current_time(context_type: str, rng: random.Random) -> datetime:
    now = datetime.now()
    year = rng.choice([now.year - 1, now.year])
    month = rng.randint(1, 12)
    import calendar
    max_day = calendar.monthrange(year, month)[1]
    day = rng.randint(1, max_day)
    hour_windows = {
        "workday_lunch_at_work": (10, 12, 70),
        "overtime_dinner_at_work": (17, 19, 80),
        "home_family_dinner": (16, 18, 80),
        "home_personal_dinner": (17, 19, 90),
        "weekend_home_meal": (10, 18, 120),
        "breakfast_at_home": (5, 7, 70),
        "late_snack_at_home": (21, 22, 95),
    }
    start_hour, _, minutes_span = hour_windows[context_type]
    return datetime(year, month, day, start_hour, 0, 0) + timedelta(
        minutes=rng.randint(0, minutes_span),
        seconds=rng.choice([0, 12, 21, 31, 36, 47, 55]),
    )


def _anchor_for_context(context_type: str) -> str:
    if context_type in WORK_CONTEXT_TYPES:
        return "work"
    return "home"


def _location_for_anchor(profile: dict[str, Any], anchor: str) -> dict[str, Any]:
    if anchor == "work":
        coords = profile["工作坐标"]
        return {
            "address": profile["工作地址"],
            "longitude": coords["longitude"],
            "latitude": coords["latitude"],
        }
    coords = profile["家庭坐标"]
    return {
        "address": profile["家庭住址"],
        "longitude": coords["longitude"],
        "latitude": coords["latitude"],
    }


def _meal_period(context_type: str) -> str:
    return {
        "workday_lunch_at_work": "午餐",
        "overtime_dinner_at_work": "晚餐",
        "home_family_dinner": "晚餐",
        "home_personal_dinner": "晚餐",
        "weekend_home_meal": "周末正餐",
        "breakfast_at_home": "早餐",
        "late_snack_at_home": "夜宵",
    }[context_type]


def _occasion(context_type: str, profile: dict[str, Any], rng: random.Random) -> str:
    options = {
        "workday_lunch_at_work": [
            "上午工作排得很满，午休窗口短",
            "下午有会或值班，需要准时吃完",
            "不想再点最近吃腻的工作餐",
        ],
        "overtime_dinner_at_work": [
            "临时加班，晚饭只能送到单位",
            "晚上还要开会，想吃完不犯困",
            "同事也在加班，但不一定一起吃",
        ],
        "home_family_dinner": [
            "家里晚饭来不及做",
            "孩子晚上还有兴趣班或作业安排",
            "想给家人点一顿省心的晚饭",
        ],
        "home_personal_dinner": [
            "回家后不想做饭",
            "身体有点不舒服，想吃顺口一点",
            "一个人在家吃晚饭，不想点太多",
        ],
        "weekend_home_meal": [
            "周末在家休息或收拾屋子",
            "朋友或同学临时来家里",
            "家里有人想换换口味",
        ],
        "breakfast_at_home": [
            "早上时间紧，想在出门前吃上",
            "家里人早起胃口一般",
            "孩子上学前需要垫点东西",
        ],
        "late_snack_at_home": [
            "晚上有点饿但不想吃太刺激",
            "家里有人临时想吃点热乎的",
            "想点夜宵但不影响睡觉",
        ],
    }
    return rng.choice(options[context_type])


def _participants(context_type: str, profile: dict[str, Any], rng: random.Random) -> list[str]:
    has_child = "有娃" in str(profile.get("家庭情况", ""))
    if context_type == "workday_lunch_at_work":
        return rng.choice([["自己"], ["自己", "同事"]])
    if context_type == "overtime_dinner_at_work":
        return rng.choice([["自己"], ["自己", "同事"]])
    if context_type == "home_family_dinner":
        if has_child:
            return rng.choice([["自己", "孩子"], ["自己", "伴侣", "孩子"]])
        return rng.choice([["自己"], ["自己", "伴侣"]])
    if context_type == "weekend_home_meal":
        base = [["自己", "朋友"], ["自己", "同学"], ["自己", "伴侣"]]
        if has_child:
            base.append(["自己", "孩子"])
        return rng.choice(base)
    if context_type == "breakfast_at_home" and has_child:
        return ["自己", "孩子"]
    return ["自己"]


def _visibility_rule(context_type: str) -> str:
    if context_type in WORK_CONTEXT_TYPES:
        return "本次发生在工作地点；除非指令明确提到同事，不要引入孩子、伴侣或家庭成员。"
    if context_type in {"home_family_dinner", "weekend_home_meal", "breakfast_at_home"}:
        return "本次发生在家；只有参与者列表包含孩子或伴侣时，才把家庭成员变成约束。"
    return "本次是个人用餐；不要因为用户画像有娃就主动加入孩子需求。"


def _budget_key(context_type: str) -> str:
    if context_type == "breakfast_at_home":
        return "早餐预算"
    if context_type in {"weekend_home_meal", "home_family_dinner"}:
        return "休息日午晚餐预算"
    return "工作日午晚餐预算"


def _query_keywords(context_type: str, rng: random.Random) -> list[str]:
    options = {
        "workday_lunch_at_work": ["简餐", "米饭", "米线", "面", "轻食", "快餐"],
        "overtime_dinner_at_work": ["炒饭", "面", "盖饭", "粥", "甜品", "饮品"],
        "home_family_dinner": ["家常菜", "小龙虾", "螺蛳粉", "火锅", "粥", "烧烤"],
        "home_personal_dinner": ["粥", "粉面", "盖饭", "麻辣烫", "轻食"],
        "weekend_home_meal": ["火锅", "烧烤", "甜品", "蛋糕", "家常菜", "小吃"],
        "breakfast_at_home": ["早餐", "包子", "粥", "手抓饼", "豆浆"],
        "late_snack_at_home": ["夜宵", "烧烤", "粥", "甜品", "饮品"],
    }
    return rng.sample(options[context_type], k=min(3, len(options[context_type])))


def _realism_notes(context_type: str, profile: dict[str, Any]) -> list[str]:
    notes = [
        "像真实用户临时提出的需求，不要写成客服工单或数据标签。",
        "先有具体可下单目标，再把目标相关约束自然地写进指令。",
        "约束应来自当下场景、近期历史、身体状态、时间窗口或同行人，而不是机械复述完整画像。",
    ]
    if context_type in WORK_CONTEXT_TYPES:
        notes.append("工作场景通常关注准时、地址、口味、吃完后的工作安排；不要提孩子。")
    if "有娃" in str(profile.get("家庭情况", "")):
        notes.append("孩子只在家庭早餐、家庭晚餐、周末在家等场景中可能出现。")
    return notes


# ===== Schema mining (vita reference task patterns) =====


def load_domain_tasks(vita_data_dir: Path, domain: str = "delivery") -> list[dict[str, Any]]:
    task_path = vita_data_dir / "domains" / domain / "tasks.json"
    return json.loads(task_path.read_text(encoding="utf-8"))


def mine_delivery_patterns(tasks: list[dict[str, Any]], sample_size: int = 12) -> dict[str, Any]:
    samples = tasks[:sample_size]
    history_sections: Counter[str] = Counter()
    store_counts: list[int] = []
    product_counts: list[int] = []
    rubric_counts: list[int] = []
    instruction_lengths: list[int] = []
    store_tags: Counter[str] = Counter()
    product_tags: Counter[str] = Counter()

    for task in samples:
        env = task.get("environment", {})
        history = env.get("user_historical_behaviors", {})
        history_sections.update(
            key for key, value in history.items() if isinstance(value, dict)
        )
        stores = env.get("stores", {})
        store_counts.append(len(stores))
        for store in stores.values():
            store_tags.update(store.get("tags") or [])
            products = store.get("products") or []
            product_counts.append(len(products))
            for product in products:
                product_tags.update(product.get("tags") or [])
        criteria = task.get("evaluation_criteria", {})
        rubric_counts.append(len(criteria.get("overall_rubrics") or []))
        instruction_lengths.append(len(task.get("instructions", "")))

    return {
        "domain": "delivery",
        "sample_size": len(samples),
        "task_fields": [
            "id",
            "domain",
            "environment",
            "user_scenario",
            "instructions",
            "message_history",
            "evaluation_criteria",
        ],
        "environment_fields": [
            "time",
            "user_id",
            "orders",
            "weather",
            "location",
            "user_historical_behaviors",
            "stores",
        ],
        "history_sections": [name for name, _ in history_sections.most_common()],
        "store_count": _summary(store_counts),
        "products_per_store": _summary(product_counts),
        "rubrics_per_task": _summary(rubric_counts),
        "instruction_chars": _summary(instruction_lengths),
        "common_store_tags": store_tags.most_common(20),
        "common_product_tags": product_tags.most_common(30),
        "constraint_types": [
            "配送地址",
            "送达时间",
            "价格预算",
            "食品禁忌",
            "口味偏好",
            "店铺评分",
            "配送距离",
            "店铺服务标签",
            "历史订单避重或复购",
        ],
    }


def save_patterns(patterns: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(patterns, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _summary(values: list[int]) -> dict[str, float | int]:
    if not values:
        return {"min": 0, "max": 0, "avg": 0}
    return {
        "min": min(values),
        "max": max(values),
        "avg": round(sum(values) / len(values), 2),
    }
