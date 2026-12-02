from __future__ import annotations

import copy
from typing import Any

from ....core.http_clients import LLMClient


def review_delivery_task_with_llm(
    task: dict[str, Any],
    profile: dict[str, Any],
    llm: LLMClient,
) -> tuple[dict[str, Any], dict[str, Any]]:
    repair_payload = _repairable_payload(task)
    semantic = llm.complete_json(
        system_prompt=(
            "你是VitaBench外卖合成数据质检员。请判断这个任务是否像真实外卖请求，"
            "且是否接近VitaBench由真实答案反推需求的风格。只输出JSON。"
            "字段：decision,reason,repair。decision只能是pass或repair。"
            "重点检查：1) 本次场景是否和配送地址/时间一致；2) 工作场景是否错误引入孩子/伴侣；"
            "3) 家庭成员是否只在相关场景出现；4) instructions是否像真实用户口吻而非规则清单；"
            "5) expected order、rubrics、instructions是否指向同一个可下单答案；"
            "6) 是否机械复述用户画像；7) 是否过度表演职业或性格；"
            "8) rubrics数量是否至少4条，是否至少覆盖时间、地址、商品内容中的两类；"
            "若rubrics不足4条或类别太单一，应判为repair并补充缺失类别的rubrics。"
            "9) rubrics中的备注要求是否能从instructions推导——如果rubrics要求'备注：不放辣'，"
            "但instructions没有提到不放辣或相关口味要求，应判为repair并将备注内容写入instructions；"
            "10) rubrics中不能出现具体商家名称——如果rubrics指定了某家店的名字，"
            "应判为repair并改为约束条件描述（评分、距离、品类）；"
            "11) rubrics中的产品规格必须是具体单一值（如'不辣'），不能是选项列表（如'[不辣,微辣,中辣]'）；"
            "12) 世界可达性——对照 candidate_stores（候选门店的名字/评分/商品清单），逐条检查 rubrics 与 instructions 的"
            "品类要求（如'应包含果茶类饮品''应包含麻辣烫'）和评分要求（如'评分4.7以上'）能否被至少一家候选门店满足。"
            "若某品类候选门店根本不提供（如要果茶但全是饭面店）、或评分要求高于所有候选门店最高分，则该任务/该条 rubric 世界不可解，"
            "应判为repair：把无法满足的品类 rubric 改为候选门店真实提供的相近品类，或把评分要求降到候选门店可达的最高分；"
            "无法合理修复时，将该条不可达 rubric 删去（但保留其余可判 rubric）。"
            "判定品类时用语义（如'樱桃肉'属于'家常菜'、'双皮奶'属于'甜品'），不要因字面不同就误判不可达。"
            "13) 旧单一致性——若 instructions 提及被取消/修改的旧单的具体品类（如'把之前点的那份盖饭取消'），"
            "该品类必须与 expected_order 中 status 为 cancelled/原始的那笔订单 products 的真实 name 语义一致"
            "（旧单是'三鲜老婆米线'就不能说成'盖饭'）。不一致会导致 agent 按指令找不到对应订单、无法取消/修改、任务不可解。"
            "应判为 repair：把 instructions 里对旧单的品类描述改成与真实旧单一致，或改为不提具体品类的泛指（'刚才那单'）。"
            "若instructions出现不必要的职业术语、把普通点餐强行绑定职业任务、或把性格写成夸张口吻，"
            "应判为repair并改得更像普通真实用户。"
            "若repair，可以修复instructions,user_goal.intent_vague,user_goal.intent_explicit,"
            "user_goal.delivery_context中的occasion/participants/task_shape/address_targets描述,"
            "user_goal.operations中的reason/recipient/query_keywords，以及evaluation_criteria中的rubrics。"
            "不要改expected order里的store_id/product_id/location/time等数据库事实。"
        ),
        user_payload={
            "profile": _visible_profile(profile),
            "task": repair_payload,
        },
    )
    decision = semantic.get("decision")
    if decision != "repair":
        return task, {"decision": "pass", "reason": semantic.get("reason", "")}

    repaired = copy.deepcopy(task)
    repair = semantic.get("repair") if isinstance(semantic.get("repair"), dict) else {}
    if isinstance(repair.get("instructions"), str) and repair["instructions"].strip():
        repaired["instructions"] = repair["instructions"].strip()
    user_goal = repaired.get("user_goal") or {}
    repair_goal = repair.get("user_goal") if isinstance(repair.get("user_goal"), dict) else {}
    for key in ["intent_vague", "intent_explicit", "delivery_context", "operations", "task_shape"]:
        if key in repair_goal and repair_goal[key]:
            user_goal[key] = repair_goal[key]
    repaired["user_goal"] = user_goal

    rubrics = _extract_rubrics(repair)
    if rubrics:
        criteria = repaired.get("evaluation_criteria") or {}
        states = criteria.get("expected_states") or []
        if states and isinstance(states[0], dict):
            states[0]["state_rubrics"] = rubrics
        criteria["expected_states"] = states
        criteria["overall_rubrics"] = rubrics
        repaired["evaluation_criteria"] = criteria

    return repaired, {
        "decision": "repair",
        "reason": semantic.get("reason", ""),
        "changed_fields": _changed_fields(task, repaired),
    }


def _repairable_payload(task: dict[str, Any]) -> dict[str, Any]:
    criteria = task.get("evaluation_criteria") or {}
    states = criteria.get("expected_states") or []
    expected_state = states[0] if states else {}
    return {
        "id": task.get("id"),
        "environment": {
            "time": (task.get("environment") or {}).get("time"),
            "location": (task.get("environment") or {}).get("location"),
        },
        "user_goal": task.get("user_goal"),
        "instructions": task.get("instructions"),
        "expected_order": _expected_order_with_names(task, (expected_state or {}).get("required_orders")),
        "rubrics": criteria.get("overall_rubrics"),
        # 候选门店清单（名字/评分/商品名）——让质检 LLM 能判断品类/评分要求是否世界可达。
        # 不给 product_id/价格等冗余，控制 payload 体积。
        "candidate_stores": _stores_digest(task),
    }


def _expected_order_with_names(task: dict[str, Any], required_orders: Any) -> Any:
    """Attach resolved store/product NAMES to each expected order for the gate.

    Orders store only product_id (benchmark schema), so the gate cannot tell what
    a cancelled/modified existing order actually contains and can't verify that
    instructions describe it correctly (e.g. "取消盖饭" while the order is 米线).
    Resolve names from environment.stores for the review payload only.
    """
    if not isinstance(required_orders, list):
        return required_orders
    stores = (task.get("environment") or {}).get("stores") or {}
    enriched: list[dict[str, Any]] = []
    for order in required_orders:
        if not isinstance(order, dict):
            continue
        clone = dict(order)
        store = stores.get(order.get("store_id")) or {}
        menu = {p.get("product_id"): p.get("name") for p in store.get("products", []) if isinstance(p, dict)}
        clone["store_name"] = store.get("name")
        clone["products"] = [
            {**p, "name": menu.get(p.get("product_id"))}
            for p in order.get("products", [])
            if isinstance(p, dict)
        ]
        enriched.append(clone)
    return enriched


def _stores_digest(task: dict[str, Any]) -> list[dict[str, Any]]:
    stores = (task.get("environment") or {}).get("stores") or {}
    out: list[dict[str, Any]] = []
    for st in (stores.values() if isinstance(stores, dict) else stores):
        if not isinstance(st, dict):
            continue
        out.append({
            "name": st.get("name"),
            "score": st.get("score"),
            "tags": st.get("tags") or [],
            "products": [p.get("name") for p in (st.get("products") or []) if isinstance(p, dict)],
        })
    return out



def _extract_rubrics(repair: dict[str, Any]) -> list[str]:
    direct = repair.get("rubrics")
    if isinstance(direct, list):
        return [str(item) for item in direct if str(item).strip()]
    criteria = repair.get("evaluation_criteria")
    if isinstance(criteria, dict) and isinstance(criteria.get("overall_rubrics"), list):
        return [str(item) for item in criteria["overall_rubrics"] if str(item).strip()]
    return []


def _visible_profile(profile: dict[str, Any]) -> dict[str, Any]:
    keys = ["职业", "性别", "年龄段", "常住地", "饮食禁忌", "家庭情况"]
    return {key: profile.get(key) for key in keys}


def _changed_fields(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    changed: list[str] = []
    for key in ["instructions", "user_goal", "evaluation_criteria"]:
        if before.get(key) != after.get(key):
            changed.append(key)
    return changed
