from __future__ import annotations

import math
import random
import re
from datetime import datetime, timedelta
from typing import Any

from ....core.http_clients import LLMClient
from .blueprint import blueprint_for_llm
from .context import context_for_llm, seed_delivery_context, vita_delivery_minutes


WEATHERS = ["晴", "多云", "小雨", "阵雨", "阴", "大雨"]


class TaskSynthesisError(Exception):
    """合成无法产出有 grounding 的任务时抛出，由 worker 捕获并跳过该任务。

    No-fallback 原则：当 LLM 没能产出可用的 rubric/instruction 时，**拒绝并丢弃**
    这个任务，而不是用模板捏造内容凑数。捏造的 rubric/订单没有 grounding，会同时
    污染 eval 和 SFT。宁缺毋滥。详见 skill: vitabench-synth-eval-repair / no-fallback 原则。
    """


def build_delivery_task(
    task_idx: int,
    profile: dict[str, Any],
    service_db: dict[str, Any],
    llm: LLMClient,
    rng: random.Random,
    delivery_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if delivery_context and isinstance(delivery_context.get("operations"), list) and delivery_context.get("operations"):
        if not delivery_context.get("current_time") or not delivery_context.get("address_targets"):
            delivery_context = None
        else:
            return _build_delivery_task_from_blueprint(
                task_idx=task_idx,
                profile=profile,
                service_db=service_db,
                llm=llm,
                rng=rng,
                blueprint=delivery_context,
            )
    task_id = f"SYN_DELIVERY_{task_idx:04d}"
    context = delivery_context or seed_delivery_context(profile, rng)
    current_time = context["current_time"]
    delivery_time = context["delivery_time"]
    location = context["location"]
    _ensure_delivery_time_reaches_some_store(context, service_db)
    delivery_time = context["delivery_time"]
    history = build_history(profile, service_db, rng, delivery_context=context)
    vague_intent = _build_vague_intent(profile, location, delivery_time, llm, context)
    goal = _select_goal_with_full_catalog(
        profile=profile,
        service_db=service_db,
        location=location,
        delivery_time=delivery_time,
        vague_intent=vague_intent,
        llm=llm,
        delivery_context=context,
    )
    store = goal["store"]
    product = goal["product"]
    instructions = goal["instructions"] or vague_intent["instructions"]
    instructions = _remove_store_product_mentions(
        instructions,
        service_db=service_db,
    )

    order_id = f"{task_id}T01"
    expected_order = {
        "order_id": order_id,
        "order_type": "delivery",
        "user_id": profile["用户id"],
        "store_id": store["store_id"],
        "note": _order_note(context, profile, product),
        "location": location,
        "dispatch_time": "",
        "shipping_time": None,
        "delivery_time": delivery_time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_price": product["price"],
        "create_time": current_time.strftime("%Y-%m-%d %H:%M:%S"),
        "update_time": current_time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": rng.choice(["processed", "paid", "in-progress", "unpaid"]),
        "products": [
            {
                "product_id": product["product_id"],
                "price": product["price"],
                "quantity": 1,
                "attributes": goal.get("selected_attributes") or _attributes_text(product.get("attributes")),
            }
        ],
    }
    # No-fallback：rubric 必须来自 LLM 的 grounded 产出；缺失或不足则拒绝该任务，不捏造。
    rubrics = _normalize_rubrics(goal.get("rubrics"))
    if rubrics is None or len(rubrics) < 4:
        raise TaskSynthesisError(
            f"{task_id}: LLM 未产出足够的 grounded rubric（得到 "
            f"{0 if rubrics is None else len(rubrics)} 条，需≥4），拒绝该任务。"
        )

    return {
        "id": task_id,
        "domain": "delivery",
        "environment": {
            "time": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "user_id": profile["用户id"],
            "orders": {},
            "weather": [
                {
                    "city": f"{profile['常住地']}市",
                    "category": rng.choice(WEATHERS),
                    "datetime": current_time.strftime("%Y-%m-%d"),
                    "temperature": sorted(rng.sample(range(12, 34), k=2)),
                    "humidity": rng.randint(45, 88),
                }
            ],
            "location": [location],
            "user_historical_behaviors": history,
            "stores": service_db["stores"],
        },
        "user_scenario": {"user_profile": _scenario_profile(profile)},
        "user_goal": {
            "intent_vague": vague_intent.get("intent") or {},
            "intent_explicit": goal.get("intent_explicit") or {},
        },
        "instructions": instructions,
        "message_history": [],
        "evaluation_criteria": {
            "expected_states": [
                {
                    "required_orders": [expected_order],
                    "optional_orders": [],
                    "state_rubrics": rubrics,
                }
            ],
            "overall_rubrics": rubrics,
        },
    }


def _ensure_delivery_time_reaches_some_store(context: dict[str, Any], service_db: dict[str, Any]) -> None:
    current_time = context.get("current_time")
    delivery_time = context.get("delivery_time")
    if not isinstance(current_time, datetime) or not isinstance(delivery_time, datetime):
        return
    min_delivery = _min_delivery_minutes_for_stores(service_db.get("stores") or {})
    if min_delivery is None:
        return
    current_deadline = (delivery_time - current_time).total_seconds() / 60.0
    required_deadline = max(26, math.ceil(min_delivery) + 10)
    if current_deadline < required_deadline:
        context["delivery_time"] = current_time + timedelta(minutes=required_deadline)


def _ensure_blueprint_deadlines_reach_stores(blueprint: dict[str, Any], service_db: dict[str, Any]) -> None:
    stores = service_db.get("stores") or {}
    for op in blueprint.get("operations") or []:
        if op.get("type") == "cancel_order":
            continue
        min_delivery = _min_delivery_minutes_for_stores(stores, address_id=op.get("address_id"))
        if min_delivery is None:
            continue
        required_deadline = max(26, math.ceil(min_delivery) + 10)
        current_deadline = max(26, int(op.get("deadline_minutes") or 45))
        if current_deadline < required_deadline:
            op["deadline_minutes"] = required_deadline


def _reachable_stores_for_deadline(stores: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    current_time = context.get("current_time")
    delivery_time = context.get("delivery_time")
    if not isinstance(current_time, datetime) or not isinstance(delivery_time, datetime):
        return stores
    deadline_minutes = (delivery_time - current_time).total_seconds() / 60.0
    reachable = {
        store_id: store
        for store_id, store in stores.items()
        if _store_delivery_minutes(store) is not None and _store_delivery_minutes(store) <= deadline_minutes
    }
    return reachable or stores


def _stores_reachable_for_blueprint(service_db: dict[str, Any], blueprint: dict[str, Any]) -> dict[str, Any]:
    stores = service_db.get("stores") or {}
    current_time = blueprint.get("current_time")
    if not isinstance(current_time, datetime):
        return stores
    reachable: dict[str, Any] = {}
    for store_id, store in stores.items():
        for op in blueprint.get("operations") or []:
            if op.get("type") == "cancel_order":
                continue
            if store.get("address_id") not in {None, op.get("address_id")}:
                continue
            if _store_reaches_deadline(store, op, current_time):
                reachable[store_id] = store
                break
    return reachable or stores


def _min_delivery_minutes_for_stores(stores: dict[str, Any], address_id: Any = None) -> float | None:
    candidates = list(stores.values())
    if address_id is not None:
        matching = [store for store in candidates if store.get("address_id") == address_id]
        if matching:
            candidates = matching
    values = [_store_delivery_minutes(store) for store in candidates]
    values = [value for value in values if value is not None]
    return min(values) if values else None


def _store_delivery_minutes(store: dict[str, Any]) -> float | None:
    dist = store.get("distance_m")
    if dist is None:
        return None
    return vita_delivery_minutes(float(dist))


def _build_delivery_task_from_blueprint(
    task_idx: int,
    profile: dict[str, Any],
    service_db: dict[str, Any],
    llm: LLMClient,
    rng: random.Random,
    blueprint: dict[str, Any],
) -> dict[str, Any]:
    task_id = f"SYN_DELIVERY_{task_idx:04d}"
    current_time = blueprint["current_time"]
    _ensure_blueprint_deadlines_reach_stores(blueprint, service_db)
    locations = _locations_from_blueprint(blueprint)
    initial_orders = _build_initial_orders_from_blueprint(
        task_id=task_id,
        profile=profile,
        service_db=service_db,
        blueprint=blueprint,
        rng=rng,
    )
    history = build_history(profile, service_db, rng, delivery_context=blueprint.get("base_context"))
    operation_plan = _select_operations_with_catalog(
        task_id=task_id,
        profile=profile,
        service_db=service_db,
        blueprint=blueprint,
        initial_orders=initial_orders,
        llm=llm,
    )
    required_orders = _orders_from_operation_plan(
        task_id=task_id,
        profile=profile,
        blueprint=blueprint,
        service_db=service_db,
        initial_orders=initial_orders,
        operation_plan=operation_plan,
        current_time=current_time,
        rng=rng,
    )
    # No-fallback：instruction 与 rubric 都必须来自 LLM 的 grounded 产出，缺失则拒绝该任务。
    llm_instruction = operation_plan.get("instructions")
    if not (isinstance(llm_instruction, str) and llm_instruction.strip()):
        raise TaskSynthesisError(f"{task_id}: LLM 未产出 instruction，拒绝该任务。")
    instructions = _remove_store_product_mentions(llm_instruction, service_db=service_db)
    rubrics = _normalize_rubrics(operation_plan.get("rubrics"))
    if rubrics is None:
        raise TaskSynthesisError(f"{task_id}: LLM 未产出 grounded rubric，拒绝该任务。")
    # 纯取消任务：删除取消原因 / 对被取消订单内容的要求（不可观测 / 逻辑错配）
    is_pure_cancel = bool(required_orders) and all(o.get("status") == "cancelled" for o in required_orders)
    rubrics = _filter_pure_cancel_rubrics(rubrics, required_orders)
    # 计数下限：常规任务≥4；纯取消任务只验取消动作，官方风格本就 rubric 少，≥1 即可
    min_rubrics = 1 if is_pure_cancel else 4
    if len(rubrics) < min_rubrics:
        raise TaskSynthesisError(
            f"{task_id}: 清洗后 grounded rubric 不足（得到 {len(rubrics)} 条，"
            f"需≥{min_rubrics}），拒绝该任务。"
        )

    # 自洽硬门：修正期望 delivery_time 使其满足自身时间 rubric（防止标准答案自违反）
    _repair_self_violating_time_rubrics(rubrics, required_orders)

    task = {
        "id": task_id,
        "domain": "delivery",
        "environment": {
            "time": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "user_id": profile["用户id"],
            "orders": initial_orders,
            "weather": [
                {
                    "city": f"{profile['常住地']}市",
                    "category": rng.choice(WEATHERS),
                    "datetime": current_time.strftime("%Y-%m-%d"),
                    "temperature": sorted(rng.sample(range(12, 34), k=2)),
                    "humidity": rng.randint(45, 88),
                }
            ],
            "location": locations,
            "user_historical_behaviors": history,
            "stores": service_db["stores"],
        },
        "user_scenario": {"user_profile": _scenario_profile(profile)},
        "user_goal": {
            "intent_vague": operation_plan.get("intent_vague") or {},
            "intent_explicit": operation_plan.get("intent_explicit") or {},
            "delivery_context": _blueprint_summary(blueprint),
            "operations": blueprint.get("operations", []),
            "task_shape": blueprint.get("task_shape", {}),
        },
        "instructions": instructions,
        "message_history": [],
        "evaluation_criteria": {
            "expected_states": [
                {
                    "required_orders": required_orders,
                    "optional_orders": [],
                    "state_rubrics": rubrics,
                }
            ],
            "overall_rubrics": rubrics,
        },
    }
    if blueprint.get("category"):
        task["task_category"] = blueprint["category"]
        task["sub_type"] = blueprint.get("sub_type")
    # v7 phrasing-mode bookkeeping: cleaner reads this to verify LLM compliance,
    # then strips it before persisting (see delivery_task_postprocess).
    tp = (blueprint.get("injections") or {}).get("time_phrasing")
    if tp:
        task["_synth_time_phrasing"] = tp
    return task


def _build_vague_intent(
    profile: dict[str, Any],
    location: dict[str, Any],
    delivery_time: datetime,
    llm: LLMClient,
    delivery_context: dict[str, Any],
) -> dict[str, Any]:
    """Generate vague-intent natural language + structured intent dict.

    Hard-reject: if the LLM omits `instructions` or `intent`, raise
    TaskSynthesisError so the orchestrator skips this task. No per-field
    fallback to deterministic templates.
    """
    semantic = llm.complete_json(
        system_prompt=(
            "你是VitaBench任务合成器。请根据用户画像和一次具体生活场景，先生成模糊化外卖需求。"
            "只输出JSON，字段为 intent,instructions。intent为结构化约束对象，"
            "至少包含预算、时间、配送地址、当下场景、口味/禁忌、评分偏好、配送时长偏好。"
            "instructions是以第二人称口吻需求描述，必须避免任何具体店名和具体的菜名。"
            "要求像真实用户临时提出的请求：可以口语化、可以包含少量背景，但不要写成字段列表。"
            "严格遵守场景边界：工作午餐/加班晚餐不要因为画像有娃就提孩子；"
            "只有家庭/周末场景且participants包含孩子时，才允许把孩子需求写入约束。"
            "配送地址必须与场景匹配：工作场景送工作地址，家庭场景送家庭地址。"
            "职业和性格只作为弱背景，不要刻意写职业术语、工作任务或性格表演；"
            "除非本次场景天然发生在工作地点且确实需要解释时间压力，否则不要把职业写进instructions。"
        ),
        user_payload={
            "profile": _visible_profile(profile),
            "delivery_context": context_for_llm(delivery_context),
            "delivery_address": location["address"],
            "deadline": delivery_time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    raw_instructions = semantic.get("instructions")
    if not isinstance(raw_instructions, str) or not raw_instructions.strip():
        raise TaskSynthesisError(
            f"LLM 未产出 vague_intent.instructions: {raw_instructions!r}"
        )
    intent = semantic.get("intent")
    if not isinstance(intent, dict) or not intent:
        raise TaskSynthesisError(
            f"LLM 未产出 vague_intent.intent: {intent!r}"
        )
    instructions = _remove_store_product_mentions(
        raw_instructions,
        service_db={"stores": {}},
    )
    return {
        "intent": intent,
        "instructions": instructions,
    }


def _select_goal_with_full_catalog(
    profile: dict[str, Any],
    service_db: dict[str, Any],
    location: dict[str, Any],
    delivery_time: datetime,
    vague_intent: dict[str, Any],
    llm: LLMClient,
    delivery_context: dict[str, Any],
) -> dict[str, Any]:
    """Pick (store, product) and write LLM-grounded instructions/rubrics.

    Hard-reject: if the LLM returns an unknown store_id, an unknown product_id,
    or omits intent_explicit / instructions / rubrics, raise TaskSynthesisError.
    No per-field fallback to deterministic templates.
    """
    stores = _reachable_stores_for_deadline(service_db["stores"], delivery_context)
    if not stores:
        stores = service_db["stores"]
    if not stores:
        raise TaskSynthesisError("service_db.stores 为空，无法选择 goal target")
    semantic = llm.complete_json(
        system_prompt=(
            "你是VitaBench任务目标生成器。请基于用户画像、模糊化需求、以及全部候选餐厅和商品，"
            "选择最合理的一家店和一道商品作为任务目标。"
            "只输出JSON，字段为 store_id,product_id,selected_attributes,intent_explicit,instructions,rubrics。"
            "instructions需要以第二人称的口吻描述需求，不能出现具体店名与具体菜名。"
            "rubrics要可用于评测用户需求是否被满足。"
            "请模拟VitaBench的真实数据思路：先把可下单商品视作真实答案，再把其价格、属性、场景、"
            "配送地址、时间窗口、同行人和忌口自然反推成用户请求与rubrics。"
            "如果选中商品有可选规格（attributes字段），请在instructions中自然表达对规格的选择偏好，"
            "并在rubrics中加入对应的产品规格要求。"
            "selected_attributes字段：从选中商品的attributes列表中选择一个具体值作为正确答案"
            "（如attributes=['不辣','微辣','中辣','特辣']，则selected_attributes='不辣'）。"
            "你可以主动设计一个具体但不泄露店名/菜名的生活细节，例如下午手术、孩子兴趣班、"
            "朋友过敏、加班会议、胃不舒服、吃腻上次口味；但该细节必须能由选中商品/店铺和环境支持。"
            "不要机械使用完整用户画像；只使用本次生活场景会实际影响点餐的个人信息。"
            "尤其不要为了呼应职业或性格而写得用力过猛：不要堆职业术语，不要把性格改写成夸张口吻，"
            "不要把普通点餐强行解释成某个职业专属事件。"
            "\n\nrubrics应覆盖以下方面（按适用性选择，不必全部包含）。"
            "下列只是分类说明，rubric文本本身必须是完整的自然陈述句，"
            "严禁把'时间约束：''配送地址：''产品规格：'这类分类标签写进rubric文本：\n"
            "- 送达时间，如'送达时间应在X点左右'\n"
            "- 配送地址，如'订单配送地址应为<具体地址>'\n"
            "- 商家约束，如'下单商家评分应在4.5以上'（描述条件，不指定店名）\n"
            "- 商品内容，如'订单应包含米线类菜品'\n"
            "- 产品规格：辣度、温度、甜度、主食类型、杯型等可选属性的具体选择（必须是单一值，不能是选项列表）\n"
            "- 数量，如'订单应包含2个商品'\n"
            "- 备注，如'订单备注应包含不放香菜'\n"
            "- 忌口/过敏约束\n"
            "\n注意：如果订单只包含一个商品，不要生成价格相关的rubric（如'总价应在X元左右'），"
            "因为单商品订单的价格由商品本身决定，agent选对商品价格就自然正确。\n"
            "\n重要约束：\n"
            "- rubrics中严禁出现具体商家名称，应描述约束条件（评分、距离、品类），而非指定某家店\n"
            "- rubrics中如果包含'备注'类要求，该备注内容必须在instructions中有明确对应\n"
            "- 备注类rubric严禁复述任何可选规格（辣度/温度/糖度/主食面型/份量/杯型，如'不辣''微辣''热饮''少冰''粗面''大份'）。"
            "这些规格已由「产品规格」类rubric验证。备注rubric只能覆盖商品规格无法表达的内容："
            "餐具、包装、加工方式（切开/分装）、配送说明、配料增减（不放香菜/多放蒜泥）、忌口等（对齐官方delivery基准）。"
            "若一条备注要求同时含可选规格与非规格内容（如'忌油炸和不辣'），只保留非规格部分（'忌油炸'），删去规格部分（'不辣'）。\n"
            "- agent只能看到instructions，看不到user_goal和rubrics，不能要求agent猜测未告知的信息\n"
            "- 评分类rubric（如'下单商家评分应在X分以上'）必须满足两条："
            "(1) 该评分要求必须口语化写进instructions（如'记得选评分高点的店，X分以上'），"
            "因为agent看不到用户画像里的评分偏好，只能从instructions获知；"
            "(2) X必须不超过候选商家里的最高评分（参考all_candidate_stores），否则任务不可解——"
            "若画像偏好高于所有候选商家评分，把X降到候选商家可达的最高分。\n"
            "- rubrics中的时间约束必须基于候选商家的delivery_minutes字段，如果最快配送是28分钟，不要写'20分钟内送达'\n"
            "- 产品规格rubric（即selected_attributes）的取值必须与instructions的口味/规格意图一致："
            "instructions说'要辣的/重口味'，规格就不能选'不辣'；说'清淡/不辣'就不能选'重辣'。"
            "二者矛盾会导致任务无法被满足。\n"
            "- 时间表达起算点：若 deadline 是相对当下的时长（'30分钟内''N分钟内''尽快送到'），"
            "instructions 必须显式写出起算锚点（如'我现在马上下单，X分钟内送到''下单后立刻派送'），"
            "否则 agent 无法判断 N 分钟从哪一时刻起算；若 deadline 是绝对时点（'18:25 之前''下午6点前送到'），"
            "instructions 直接写出该绝对时点即可。两类不要混用。\n"
            + _rubric_range_prompt(delivery_context)
        ),
        user_payload={
            "profile": _visible_profile(profile),
            "delivery_context": context_for_llm(delivery_context),
            "vague_intent": vague_intent.get("intent"),
            "delivery_address": location["address"],
            "deadline": delivery_time.strftime("%Y-%m-%d %H:%M:%S"),
            "all_candidate_stores": _catalog_for_llm(stores),
        },
    )
    store_id = semantic.get("store_id")
    selected_store = stores.get(store_id)
    if selected_store is None:
        raise TaskSynthesisError(
            f"LLM 选了未知 store_id={store_id!r}; 不在候选 catalog 中"
        )
    selected_product = _find_product_by_id(selected_store, semantic.get("product_id"))
    if selected_product is None:
        raise TaskSynthesisError(
            f"LLM 选了未知 product_id={semantic.get('product_id')!r} on store_id={store_id!r}"
        )
    intent_explicit = semantic.get("intent_explicit")
    if not isinstance(intent_explicit, dict) or not intent_explicit:
        raise TaskSynthesisError(
            f"LLM 未产出 goal.intent_explicit: {intent_explicit!r}"
        )
    instructions_raw = semantic.get("instructions") or vague_intent.get("instructions")
    if not isinstance(instructions_raw, str) or not instructions_raw.strip():
        raise TaskSynthesisError(
            f"LLM 未产出 goal.instructions: {semantic.get('instructions')!r}"
        )
    rubrics_raw = semantic.get("rubrics")
    if not isinstance(rubrics_raw, list) or not rubrics_raw:
        raise TaskSynthesisError(
            f"LLM 未产出 goal.rubrics: {rubrics_raw!r}"
        )
    # Same alignment as the multi-op path: the LLM picked store + wrote rubric
    # in one turn and may have over-stated the score threshold.
    aligned_rubrics, aligned_instructions = _align_score_rubrics_with_stores(
        target_stores=[selected_store],
        rubrics=rubrics_raw,
        instructions=instructions_raw,
    )
    return {
        "store": selected_store,
        "product": selected_product,
        "selected_attributes": semantic.get("selected_attributes") or "",
        "intent_explicit": intent_explicit,
        "instructions": aligned_instructions or instructions_raw,
        "rubrics": aligned_rubrics,
    }


def build_history(
    profile: dict[str, Any],
    service_db: dict[str, Any],
    rng: random.Random,
    delivery_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Real eval env get_user_historical_behaviors carries exactly these identity
    # keys (the 5 meal sections are appended below). Synth profiles also hold
    # 性格/饮食禁忌/家庭情况 — keep them as generation-internal signals, but do
    # NOT leak them into the tool return, or the model learns to depend on
    # fields that never appear at eval time.
    HISTORY_IDENTITY_KEYS = (
        "用户id", "职业", "性别", "年龄段", "常住地", "家庭住址", "工作地址",
    )
    history = {
        key: profile[key]
        for key in HISTORY_IDENTITY_KEYS
        if key in profile
    }
    sections = [
        ("早餐", "早餐预算", ["豆浆", "粥", "包子", "轻食"]),
        ("工作日午晚餐", "工作日午晚餐预算", ["低脂", "清淡", "米线", "健康餐"]),
        ("休息日午晚餐", "休息日午晚餐预算", ["家庭套餐", "亲子餐", "粤菜", "日料"]),
        ("甜点饮品小吃", "早餐预算", ["低糖饮品", "乌龙茶", "水果捞", "咖啡"]),
        ("夜宵", "工作日午晚餐预算", ["养胃粥", "小份菜", "无辣", "易消化"]),
    ]
    stores = list(service_db["stores"].values())
    # Defensive: only sample from stores that actually have products. Upstream
    # (_assemble_stores) already drops empty storefronts, but build_history must
    # never crash on rng.choice([]) if a malformed service_db slips through.
    stores = [s for s in stores if s.get("products")]
    for section, budget_key, searches in sections:
        if not stores:
            break
        picked_stores = rng.sample(stores, k=min(3, len(stores)))
        orders = []
        categories = []
        for store in picked_stores:
            product = rng.choice(store["products"])
            orders.append({"店铺": store["name"], "商品": product["name"]})
            categories.append(f"{_category_from_store(store)}（平均{int(product['price'])}元）")
        history[section] = {
            "常消费类目": categories[:3],
            "订单消费价格区间": profile.get("消费画像", {}).get(budget_key, "20~50元"),
            "店铺评分偏好": profile.get("消费画像", {}).get("评分偏好", "4.5分以上"),
            "配送时长偏好": profile.get("消费画像", {}).get("配送时长偏好", "35分钟内"),
            "配送距离偏好": f"0~{profile.get('地理画像', {}).get('工作日活动半径米', 3500)}m",
            "近期订单": orders,
            "搜索记录": searches,
        }
    return history


def _catalog_for_llm(stores: dict[str, Any]) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = []
    for store in stores.values():
        dist = store.get("distance_m") or 0
        catalog.append(
            {
                "store_id": store.get("store_id"),
                "name": store.get("name"),
                "score": store.get("score"),
                "distance_m": dist,
                "delivery_minutes": round(25.0 + dist * 0.006510, 1),
                "location": store.get("location"),
                "tags": store.get("tags"),
                "products": [
                    {
                        "product_id": product.get("product_id"),
                        "name": product.get("name"),
                        "price": product.get("price"),
                        "tags": product.get("tags"),
                        "attributes": product.get("attributes"),
                    }
                    for product in store.get("products", [])
                ],
            }
        )
    return catalog


def _find_product_by_id(store: dict[str, Any], product_id: Any) -> dict[str, Any] | None:
    if not isinstance(product_id, str):
        return None
    for product in store.get("products", []):
        if product.get("product_id") == product_id:
            return product
    return None


def _initial_orders_for_llm(
    initial_orders: dict[str, Any],
    service_db: dict[str, Any],
) -> dict[str, Any]:
    """LLM-facing view of existing orders with product/store NAMES resolved.

    The stored order carries only product_id (benchmark schema has no name), so
    the instruction-writing LLM cannot tell what the to-be-cancelled/modified
    order actually contains and ends up inventing a dish (e.g. writes "取消盖饭"
    when the existing order is 米线). Resolve product_id -> name against the store
    menu here, for the prompt only; the persisted order is left untouched.
    """
    stores = service_db.get("stores") or {}
    view: dict[str, Any] = {}
    for oid, order in (initial_orders or {}).items():
        if not isinstance(order, dict):
            continue
        clone = dict(order)
        store = stores.get(order.get("store_id")) or {}
        clone["store_name"] = store.get("name")
        clone["products"] = [
            {
                **p,
                "name": (_find_product_by_id(store, p.get("product_id")) or {}).get("name"),
            }
            for p in order.get("products", [])
            if isinstance(p, dict)
        ]
        view[oid] = clone
    return view


def _select_operations_with_catalog(
    task_id: str,
    profile: dict[str, Any],
    service_db: dict[str, Any],
    blueprint: dict[str, Any],
    initial_orders: dict[str, Any],
    llm: LLMClient,
) -> dict[str, Any]:
    stores = _stores_reachable_for_blueprint(service_db, blueprint)
    reachable_service_db = {**service_db, "stores": stores}
    semantic = llm.complete_json(
        system_prompt=(
            "你是VitaBench外卖多操作任务生成器。请基于任务蓝图、已有订单和全部候选餐厅商品，"
            "为每个operation选择可执行目标，并生成自然用户指令与rubrics。只输出JSON。"
            "字段为 instructions,intent_vague,intent_explicit,operation_targets,rubrics。"
            "operation_targets数组每项含 op_id,store_id,product_ids,note,status。"
            "create_order需要选择目标商家和1到3个商品；cancel_order必须引用已有订单，不需要新商品；"
            "modify_order应选择修改后的商家商品或备注，并保留source_order_id语义。"
            "instructions不要出现具体店名和商品名，但要自然表达第三方地址、取消/修改、多订单、定时送达等需求。"
            "若指令需要提及被取消/修改的旧单（如'把之前点的那份X取消'），X必须用品类口语描述"
            "（粉面/米线/烧烤/盖饭/奶茶等），且必须与initial_orders里该订单products的真实name语义一致，"
            "严禁凭空编造旧单内容（旧单是米线就不能说成盖饭），否则agent查到的真实订单与指令不符、任务不可解。"
            "职业和性格是弱背景，不要堆职业术语或过度表演。"
            "note字段应包含具体订单备注（如'不放香菜''汤粉分离''多加一双筷子'），如无特殊备注则为空字符串。"
            "\n\nrubrics应覆盖以下方面（按适用性选择，不必全部包含）。"
            "下列只是分类说明，rubric文本本身必须是完整的自然陈述句，"
            "严禁把'时间约束：''配送地址：''产品规格：'这类分类标签写进rubric文本：\n"
            "- 送达时间，如'送达时间应在X点左右'或'X之前送到'\n"
            "- 配送地址，如'订单配送地址应为<具体地址>'\n"
            "- 商家约束，如'下单商家评分应在4.5以上'（描述条件，不指定店名）\n"
            "- 商品内容，如'订单应包含烤鱼类菜品'\n"
            "- 产品规格：如辣度、温度、甜度、主食类型、杯型等可选属性的具体选择"
            "（必须是单一值，不能是选项列表）\n"
            "- 数量，如'订单应包含2个商品'\n"
            "- 备注，如'订单备注应包含不放香菜'\n"
            "- 忌口/过敏约束\n"
            "- 取消/修改的状态变更\n"
            "\n重要约束：\n"
            "- rubrics中严禁出现具体商家名称，应描述约束条件（评分、距离、品类），而非指定某家店\n"
            "- rubrics中如果包含'备注'类要求，该备注内容必须在instructions中有明确对应\n"
            "- 备注类rubric严禁复述任何可选规格（辣度/温度/糖度/主食面型/份量/杯型，如'不辣''微辣''热饮''少冰''粗面''大份'）。"
            "这些规格已由「产品规格」类rubric验证。备注rubric只能覆盖商品规格无法表达的内容："
            "餐具、包装、加工方式（切开/分装）、配送说明、配料增减（不放香菜/多放蒜泥）、忌口等（对齐官方delivery基准）。"
            "若一条备注要求同时含可选规格与非规格内容（如'忌油炸和不辣'），只保留非规格部分（'忌油炸'），删去规格部分（'不辣'）。\n"
            "- agent只能看到instructions，看不到user_goal和rubrics，不能要求agent猜测未告知的信息\n"
            "- 评分类rubric（如'下单商家评分应在X分以上'）必须满足两条："
            "(1) 该评分要求必须口语化写进instructions（如'记得选评分高点的店，X分以上'），"
            "因为agent看不到用户画像里的评分偏好，只能从instructions获知；"
            "(2) X必须不超过候选商家里的最高评分（参考all_candidate_stores），否则任务不可解——"
            "若画像偏好高于所有候选商家评分，把X降到候选商家可达的最高分。\n"
            "- rubrics中的时间约束必须基于候选商家的delivery_minutes字段，如果最快配送是28分钟，不要写'20分钟内送达'\n"
            "- 产品规格rubric的取值必须与instructions的口味/规格意图一致："
            "instructions说'要辣的/重口味'，规格rubric就不能写'不辣'；说'清淡/不辣'就不能写'重辣'。"
            "二者矛盾会导致任务无法被满足。\n"
            "- 时间表达起算点：若 deadline 是相对当下的时长（'30分钟内''N分钟内''尽快送到'），"
            "instructions 必须显式写出起算锚点（如'我现在马上下单，X分钟内送到''下单后立刻派送'），"
            "否则 agent 无法判断 N 分钟从哪一时刻起算；若 deadline 是绝对时点（'18:25 之前''下午6点前送到'），"
            "instructions 直接写出该绝对时点即可。两类不要混用。\n"
            "- 显式品类一致性：若 instructions 提到具体品类（饮品/甜品/热饮/冰饮/米线/麻辣烫/烤鱼/盖浇饭等），"
            "operation_targets 选中的商品 name 或 tags 必须真的覆盖该品类——'饮品'对应饮料/奶茶/咖啡，"
            "'米线'对应米线/螺蛳粉，不能用相近商品（拉面/意面/盖饭）兜底。"
            "若候选 store 菜单中找不到匹配该品类的商品，宁可换一个 store，也不要错配品类。\n"
            + _rubric_range_prompt(blueprint)
            + _time_phrasing_clause(blueprint)
        ),
        user_payload={
            "profile": _visible_profile(profile),
            "blueprint": blueprint_for_llm(blueprint),
            "initial_orders": _initial_orders_for_llm(initial_orders, service_db),
            "all_candidate_stores": _catalog_for_llm(stores),
        },
    )
    if not isinstance(semantic.get("operation_targets"), list) or not semantic["operation_targets"]:
        raise TaskSynthesisError(
            f"{task_id}: LLM 未产出 operation_targets，拒绝该任务（不再用 fallback 顶替）。"
        )
    # The LLM may hallucinate a store_id/product_id that is not in the catalog we
    # showed it, or pick a store whose menu doesn't actually carry the requested
    # category (饮品/甜品/米线 等). Either way, fallback substitution would create
    # a store/category mismatch that quietly tanks teacher reward. Hard-reject
    # the whole task instead.
    semantic["operation_targets"] = _repair_operation_targets(
        task_id, semantic["operation_targets"], blueprint, reachable_service_db,
    )
    # Auto-align any "评分≥X" rubric/instruction clauses with the actually-picked
    # store scores (the LLM writes rubrics in the same turn as it picks stores
    # and doesn't self-check). Lowers or drops over-strict thresholds so the
    # downstream feasibility gate doesn't reject otherwise-usable tasks.
    target_stores = [
        stores.get(t.get("store_id"))
        for t in semantic["operation_targets"]
        if isinstance(t, dict) and stores.get(t.get("store_id"))
    ]
    aligned_rubrics, aligned_instructions = _align_score_rubrics_with_stores(
        target_stores=target_stores,
        rubrics=semantic.get("rubrics") or [],
        instructions=semantic.get("instructions") or "",
    )
    semantic["rubrics"] = aligned_rubrics
    if aligned_instructions:
        semantic["instructions"] = aligned_instructions
    return semantic


def _repair_operation_targets(
    task_id: str,
    targets: list[Any],
    blueprint: dict[str, Any],
    service_db: dict[str, Any],
) -> list[dict[str, Any]]:
    stores = service_db.get("stores") or {}
    ops_by_id = {str(op.get("op_id")): op for op in blueprint.get("operations") or [] if isinstance(op, dict)}
    repaired: list[dict[str, Any]] = []
    for target in targets:
        if not isinstance(target, dict):
            raise TaskSynthesisError(f"{task_id}: operation_target 不是 dict，拒绝该任务。")
        op_id = str(target.get("op_id") or "")
        op = ops_by_id.get(op_id) or {}
        op_type = op.get("type")
        if op_type == "cancel_order":
            repaired.append(target)
            continue
        store = stores.get(target.get("store_id"))
        if store is None:
            raise TaskSynthesisError(
                f"{task_id}: op {op_id} store_id={target.get('store_id')!r} 不在候选 catalog；不再 fallback，拒绝该任务。"
            )
        valid_pids = {p.get("product_id") for p in store.get("products") or []}
        pids = [pid for pid in (target.get("product_ids") or []) if pid in valid_pids]
        if not pids:
            raise TaskSynthesisError(
                f"{task_id}: op {op_id} product_ids={target.get('product_ids')!r} 不在 store {store.get('store_id')} 菜单；拒绝该任务。"
            )
        if not _op_category_grounded(op, store, pids):
            raise TaskSynthesisError(
                f"{task_id}: op {op_id} keywords={op.get('query_keywords')!r} 无法在 store {store.get('store_id')}({store.get('name')}) 菜单中 ground；拒绝该任务。"
            )
        target["product_ids"] = pids
        repaired.append(target)
    return repaired


# Match rubric phrasing like "下单商家评分应在4.5分以上" / "评分应在4.5以上"
# Mirrors quality/feasibility.py:_STORE_SCORE_RE so the same conflicts are caught.
_RUBRIC_SCORE_RE = re.compile(r"评分应在\s*(\d+(?:\.\d+)?)\s*(?:分)?(?:及)?以上")
# Match instruction phrasing like "评分4.5分以上的店" / "选评分4.5+的店".
# Looser than the rubric form because user-voice instructions vary.
_INSTRUCTION_SCORE_RE = re.compile(r"评分\s*(\d+(?:\.\d+)?)\s*分?(?:以上|\+)")


def _align_score_rubrics_with_stores(
    target_stores: list[dict[str, Any]],
    rubrics: list[str],
    instructions: str,
) -> tuple[list[str], str]:
    """Align rubric/instruction store-score thresholds with the actually-picked stores.

    LLM 在选 store 和写 rubric 时是同一回合，但不会回头自查：rubric 写 "评分≥4.5"
    却给 op 选了 3.8 分的 store，feasibility gate 会判 rubric_store_score_conflict。

    后处理：用所有目标 store 的最低评分做 anchor，
      - 若 rubric 阈值 > anchor 且 anchor >= 4.0：把阈值降到 anchor
      - 若 rubric 阈值 > anchor 且 anchor <  4.0：直接删整条评分 rubric
        （3.x 分的店没法用"评分高"的语义包装，硬留会让 instructions 看起来骗人）
    instructions 同步：找口语化的"评分 X 分以上"，按同规则替换或抹掉那段从句。
    """
    if not target_stores or not rubrics:
        return rubrics, instructions

    scores: list[float] = []
    for store in target_stores:
        try:
            scores.append(float(store.get("score")))
        except (TypeError, ValueError):
            continue
    if not scores:
        return rubrics, instructions
    anchor = min(scores)
    # Floor to one decimal so "4.27" doesn't bleed into rubric text.
    anchor_floor = math.floor(anchor * 10) / 10
    drop_threshold = 4.0  # below this, the score-rubric is dropped, not lowered

    new_rubrics: list[str] = []
    rubric_changed = False
    for rubric in rubrics:
        if not isinstance(rubric, str):
            new_rubrics.append(rubric)
            continue
        match = _RUBRIC_SCORE_RE.search(rubric)
        if not match:
            new_rubrics.append(rubric)
            continue
        try:
            threshold = float(match.group(1))
        except ValueError:
            new_rubrics.append(rubric)
            continue
        if threshold <= anchor + 1e-9:
            new_rubrics.append(rubric)
            continue
        rubric_changed = True
        if anchor_floor < drop_threshold:
            # Drop entirely — don't keep a "评分 3.8 以上" rubric that reads odd.
            continue
        replaced = _RUBRIC_SCORE_RE.sub(f"评分应在{anchor_floor:.1f}分以上", rubric)
        new_rubrics.append(replaced)

    new_instructions = instructions
    if rubric_changed and isinstance(instructions, str) and instructions:
        if anchor_floor < drop_threshold:
            new_instructions = _strip_score_clause(instructions)
        else:
            new_instructions = _INSTRUCTION_SCORE_RE.sub(
                f"评分{anchor_floor:.1f}分以上", instructions
            )

    return new_rubrics, new_instructions


def _strip_score_clause(instructions: str) -> str:
    """Remove the natural-language score requirement from instructions.

    Cuts the smallest enclosing comma/period segment that contains the score
    expression so the surrounding sentence stays grammatical.
    """
    match = _INSTRUCTION_SCORE_RE.search(instructions)
    if not match:
        return instructions
    # Find segment boundaries: nearest [，,。.；;] on each side
    span_lo, span_hi = match.span()
    seps = "，,。.；;"
    left = span_lo
    while left > 0 and instructions[left - 1] not in seps:
        left -= 1
    right = span_hi
    while right < len(instructions) and instructions[right] not in seps:
        right += 1
    # Eat one trailing separator so we don't leave double "，，"
    if right < len(instructions) and instructions[right] in seps:
        right += 1
    cleaned = (instructions[:left] + instructions[right:]).strip()
    # Avoid leaving a leading comma if the score clause was the first segment.
    while cleaned and cleaned[0] in seps:
        cleaned = cleaned[1:].lstrip()
    return cleaned


# Explicit-category keywords: when an op carries one of these as a query keyword,
# the matched product's name OR tags must literally contain that keyword (or a
# documented synonym). If grounding fails, we hard-reject — picking a "similar
# but different" product (米线 → 拉面, 饮品 → 意面) is the v6 root cause for
# 13 of 22 drop candidates.
_CATEGORY_SYNONYMS: dict[str, tuple[str, ...]] = {
    "饮品": ("饮品", "饮料", "奶茶", "果汁", "茶饮", "咖啡", "汽水", "可乐", "雪碧", "豆浆", "酸奶", "矿泉水"),
    "甜品": ("甜品", "蛋糕", "布丁", "冰淇淋", "雪糕", "甜筒", "蛋挞", "马卡龙", "千层", "慕斯", "提拉米苏"),
    "热饮": ("热饮", "热奶茶", "热咖啡", "热豆浆", "热可可", "暖暖", "热"),
    "冰饮": ("冰饮", "冰", "冰镇", "冷萃", "冰咖啡", "冰奶茶", "冰拿铁"),
    "提神饮品": ("咖啡", "美式", "拿铁", "espresso", "拿铁", "卡布奇诺", "意式"),
    "米线": ("米线", "粉", "螺蛳粉", "桂林米粉"),
    "骨汤麻辣烫": ("麻辣烫", "骨汤", "冒菜"),
    "盖浇饭": ("盖浇饭", "盖饭", "拌饭", "饭"),
    "烤鱼": ("烤鱼",),
    "火锅": ("火锅", "麻辣香锅", "干锅"),
}


def _op_category_grounded(op: dict[str, Any], store: dict[str, Any], pids: list[str]) -> bool:
    """Check that at least one selected product literally fits one of the op's
    explicit category keywords. Non-explicit/general keywords (美食/外卖/午餐/正餐)
    skip the check — they don't carry a category constraint.
    """
    keywords = [str(k) for k in (op.get("query_keywords") or []) if isinstance(k, str) and k.strip()]
    if not keywords:
        return True
    explicit = [k for k in keywords if k in _CATEGORY_SYNONYMS]
    if not explicit:
        return True  # no category-style keyword → nothing to ground
    chosen_products = [_find_product_by_id(store, pid) for pid in pids]
    chosen_products = [p for p in chosen_products if isinstance(p, dict)]
    if not chosen_products:
        return False
    for keyword in explicit:
        synonyms = _CATEGORY_SYNONYMS[keyword]
        hit = False
        for product in chosen_products:
            text = f"{product.get('name') or ''} {' '.join(product.get('tags') or [])}"
            if any(syn in text for syn in synonyms):
                hit = True
                break
        if not hit:
            return False
    return True


def _build_initial_orders_from_blueprint(
    task_id: str,
    profile: dict[str, Any],
    service_db: dict[str, Any],
    blueprint: dict[str, Any],
    rng: random.Random,
) -> dict[str, Any]:
    current_time = blueprint["current_time"]
    initial_orders: dict[str, Any] = {}
    for op_idx, op in enumerate(blueprint.get("operations", [])):
        if op.get("type") not in {"cancel_order", "modify_order"}:
            continue
        source_order_id = op.get("source_order_id") or f"{task_id}O{len(initial_orders) + 1:02d}"
        # Write the resolved id back so the cancel/lookup path agrees and the
        # existing order carries a task-derived id (eval format), not a placeholder.
        op["source_order_id"] = source_order_id
        target = _target_for_operation(blueprint, op)
        store = _best_store_for_address(service_db, op.get("address_id"))
        product = (store.get("products") or [{}])[0]
        initial_orders[source_order_id] = {
            "order_id": source_order_id,
            "order_type": "delivery",
            "user_id": profile["用户id"],
            "store_id": store.get("store_id"),
            "note": "",
            "location": target["location"],
            "dispatch_time": "",
            "shipping_time": None,
            "delivery_time": "",
            "total_price": product.get("price", 20),
            "create_time": (current_time - timedelta(minutes=rng.choice([5, 10, 15, 20]))).strftime("%Y-%m-%d %H:%M:%S"),
            "update_time": (current_time - timedelta(minutes=1)).strftime("%Y-%m-%d %H:%M:%S"),
            "status": rng.choice(["paid", "processed", "unpaid"]),
            "products": [
                {
                    "product_id": product.get("product_id"),
                    "price": product.get("price", 20),
                    "quantity": 1,
                    "attributes": _attributes_text(product.get("attributes")),
                }
            ],
        }
    return initial_orders


def _orders_from_operation_plan(
    task_id: str,
    profile: dict[str, Any],
    blueprint: dict[str, Any],
    service_db: dict[str, Any],
    initial_orders: dict[str, Any],
    operation_plan: dict[str, Any],
    current_time: datetime,
    rng: random.Random,
) -> list[dict[str, Any]]:
    target_by_op = {
        str(target.get("op_id")): target
        for target in operation_plan.get("operation_targets", [])
        if isinstance(target, dict)
    }
    orders: list[dict[str, Any]] = []
    reorder_order_ids: set[str] = set()
    create_idx = 1
    for op_idx, op in enumerate(blueprint.get("operations", [])):
        op_type = op.get("type")
        target = target_by_op.get(str(op.get("op_id"))) or {}
        if op_type == "cancel_order":
            source_id = op.get("source_order_id")
            order = dict(initial_orders.get(source_id) or {})
            if not order:
                continue
            order["status"] = "cancelled"
            order["update_time"] = current_time.strftime("%Y-%m-%d %H:%M:%S")
            orders.append(order)
            continue
        if op_type == "modify_order" and op.get("modify_target") != "note":
            source_id = op.get("source_order_id")
            original = dict(initial_orders.get(source_id) or {})
            if original:
                original["status"] = "cancelled"
                original["update_time"] = current_time.strftime("%Y-%m-%d %H:%M:%S")
                orders.append(original)
            order_id = f"{task_id}T{create_idx:02d}"
            create_idx += 1
        elif op_type == "modify_order":
            order_id = op.get("source_order_id")
        else:
            order_id = f"{task_id}T{create_idx:02d}"
            create_idx += 1
            # 真正的"重新下单/新建"单（非 cancel、非 modify 派生）：才允许 reorder 换品
            reorder_order_ids.add(order_id)
        target_store = service_db["stores"].get(target.get("store_id"))
        if target_store and not _store_reaches_deadline(target_store, op, current_time):
            target_store = None
        store = target_store or _best_reachable_store_for_operation(service_db, op, current_time)
        products = _products_from_target(store, target, max_count=max(1, int(op.get("product_count") or 1)), offset=op_idx)
        location = _target_for_operation(blueprint, op)["location"]
        create_time = current_time + timedelta(minutes=3 * create_idx)
        deadline = current_time + timedelta(minutes=max(26, int(op.get("deadline_minutes") or 45)))
        orders.append(
            {
                "order_id": order_id,
                "order_type": "delivery",
                "user_id": profile["用户id"],
                "store_id": store["store_id"],
                "note": target.get("note") or op.get("note") or "",
                "location": location,
                "dispatch_time": "",
                "shipping_time": None,
                "delivery_time": deadline.strftime("%Y-%m-%d %H:%M:%S"),
                "total_price": round(sum(float(product.get("price") or 0) for product in products), 2),
                "create_time": create_time.strftime("%Y-%m-%d %H:%M:%S"),
                "update_time": create_time.strftime("%Y-%m-%d %H:%M:%S"),
                "status": target.get("status") or op.get("status") or rng.choice(["paid", "processed", "in-progress", "unpaid"]),
                "products": [
                    {
                        "product_id": product.get("product_id"),
                        "price": product.get("price"),
                        "quantity": 1,
                        "attributes": _attributes_text(product.get("attributes")),
                    }
                    for product in products
                ],
            }
        )
    return _sanitize_required_orders(orders, service_db, reorder_order_ids=reorder_order_ids)


def _locations_from_blueprint(blueprint: dict[str, Any]) -> list[dict[str, Any]]:
    locations = []
    seen: set[str] = set()
    for target in blueprint.get("address_targets", []):
        loc = target.get("location")
        if not isinstance(loc, dict):
            continue
        key = f"{loc.get('longitude')},{loc.get('latitude')},{loc.get('address')}"
        if key in seen:
            continue
        seen.add(key)
        locations.append(loc)
    return locations


def _target_for_operation(blueprint: dict[str, Any], op: dict[str, Any]) -> dict[str, Any]:
    for target in blueprint.get("address_targets", []):
        if target.get("address_id") == op.get("address_id"):
            return target
    return blueprint.get("address_targets", [{}])[0]


def _best_reachable_store_for_operation(
    service_db: dict[str, Any],
    op: dict[str, Any],
    current_time: datetime,
) -> dict[str, Any]:
    stores = list(service_db["stores"].values())
    if not stores:
        raise TaskSynthesisError("service_db.stores 为空，无法选择 store for operation")
    matching = [store for store in stores if store.get("address_id") == op.get("address_id")]
    candidates = matching or stores
    reachable = [store for store in candidates if _store_reaches_deadline(store, op, current_time)]
    candidates = reachable or candidates
    return sorted(candidates, key=lambda store: float(store.get("score") or 4.0), reverse=True)[0]


def _store_reaches_deadline(store: dict[str, Any], op: dict[str, Any], current_time: datetime) -> bool:
    delivery_minutes = _store_delivery_minutes(store)
    if delivery_minutes is None:
        return True
    deadline_minutes = max(26, int(op.get("deadline_minutes") or 45))
    return delivery_minutes <= deadline_minutes

def _best_store_for_address(service_db: dict[str, Any], address_id: Any) -> dict[str, Any]:
    stores = list(service_db["stores"].values())
    if not stores:
        raise TaskSynthesisError("service_db.stores 为空，无法选择 store for address")
    matching = [store for store in stores if store.get("address_id") == address_id]
    candidates = matching or stores
    return sorted(candidates, key=lambda store: float(store.get("score") or 4.0), reverse=True)[0]


def _products_from_target(store: dict[str, Any], target: dict[str, Any], max_count: int, offset: int = 0) -> list[dict[str, Any]]:
    product_ids = target.get("product_ids") if isinstance(target.get("product_ids"), list) else []
    products = []
    for product_id in product_ids:
        found = _find_product_by_id(store, product_id)
        if found:
            products.append(found)
    if not products:
        products = _offset_products(store, offset, max_count)
    return products[:max_count]


# 订单 note 不应包含合成器内部的"任务要求/蓝图"元词。这些词出现在 note 里，说明
# 合成器把内部任务说明误写进了顾客备注（如 SYN_DELIVERY_0004 的 note 被塞进
# "需包含双人小火锅套餐和热饮，预算80-150元，要求30分钟内送达，评分4.3分以上"）。
# 真实顾客备注只会是忌口/餐具/加工/配送等具体说明，不会谈预算/评分/品类匹配等任务指标。
# 注意：模式之间不应重叠（如不要同时放"分钟内送达"和"分钟内"），否则一条普通顾客语
# 会被重复计数误清。详见 docs/analysis/expected-order-malformation-finding.md。
_NOTE_META_PATTERNS = [
    "预算", "评分", "分以上", "需包含", "与旧单不同",
    "元之间", "元以内", "满足场景", "满足约束", "rubric", "品类匹配", "重新下单",
]


def _sanitize_order_note(note: Any) -> str:
    """剔除被误填进 note 的任务要求/蓝图文本；真实顾客备注原样保留。"""
    if not isinstance(note, str) or not note.strip():
        return note if isinstance(note, str) else ""
    hits = sum(1 for p in _NOTE_META_PATTERNS if p in note)
    # 命中 >=2 个元词，判定为蓝图/任务要求被误填，清空（无真实顾客备注可保留）
    if hits >= 2:
        return ""
    return note


def _product_key(order: dict[str, Any]) -> tuple:
    return (
        order.get("store_id"),
        tuple(p.get("product_id") for p in order.get("products", [])),
    )


def _sanitize_required_orders(
    orders: list[dict[str, Any]],
    service_db: dict[str, Any],
    reorder_order_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """对物化后的期望订单做确定性清洗：

    1) note 卫生：剔除被误填的任务要求/蓝图文本。
    2) reorder 必须换单：若存在被取消订单，真正的"重新下单"新单不得与被取消旧单
       同店同品（指令语义是"重新点一份"，复制旧单属合成失败）。冲突时同店换品，
       同店单品则换到不同商家的商品。
       注意：仅对**真正的 cancel→reorder 新单**生效。modify_order（改地址/数量/规格）
       派生的新单必须保留原商品，**不在换单范围**——通过 reorder_order_ids 限定。
       reorder_order_ids=None 时退回旧行为（对所有非取消单生效），但调用方应尽量传入。
    详见 docs/analysis/expected-order-malformation-finding.md。
    """
    # 1) note 卫生
    for o in orders:
        o["note"] = _sanitize_order_note(o.get("note"))

    # 2) reorder 必须换单
    cancelled_keys = {
        _product_key(o) for o in orders if o.get("status") == "cancelled"
    }
    cancelled_stores = {
        o.get("store_id") for o in orders if o.get("status") == "cancelled"
    }
    if cancelled_keys:
        for o in orders:
            if o.get("status") == "cancelled":
                continue
            # 仅对真正的 reorder 新单换品；modify_order 派生的新单必须保留原商品
            if reorder_order_ids is not None and o.get("order_id") not in reorder_order_ids:
                continue
            if _product_key(o) not in cancelled_keys:
                continue
            current_ids = {p.get("product_id") for p in o.get("products", [])}
            # 优先：同店换一个不同商品
            store = service_db.get("stores", {}).get(o.get("store_id"))
            replacement = None
            repl_store = o.get("store_id")
            if store:
                replacement = next(
                    (
                        p for p in (store.get("products") or [])
                        if p.get("product_id") not in current_ids
                    ),
                    None,
                )
            # 同店无其他商品（单品店）：换一个不同的商家，取其首个商品
            if replacement is None:
                for sid, st in (service_db.get("stores") or {}).items():
                    if sid in cancelled_stores:
                        continue
                    prods = st.get("products") or []
                    cand = next(
                        (p for p in prods if p.get("product_id") not in current_ids),
                        None,
                    )
                    if cand is not None:
                        replacement = cand
                        repl_store = sid
                        break
            if replacement is None:
                continue  # 无任何可替换商品（极少见），保留原状
            o["store_id"] = repl_store
            o["products"] = [
                {
                    "product_id": replacement.get("product_id"),
                    "price": replacement.get("price"),
                    "quantity": 1,
                    "attributes": _attributes_text(replacement.get("attributes")),
                }
            ]
            o["total_price"] = round(float(replacement.get("price") or 0), 2)
    return orders


import re as _re_cancel

# 纯取消任务（required_orders 全部 status=cancelled）只应验证"取消动作本身"。
# 官方 delivery 基准里 15 个取消任务全部 cancel+reorder，无纯取消，且 92 条 rubric 中
# 取消原因类 0 条、被取消单地址/品类/评分类 0 条——运行时工具不暴露这些字段，且对
# 一个"要取消的订单"提内容/画像要求逻辑错配。因此纯取消任务删除这两类 rubric。
# 详见 docs/analysis/batch-01.md（0022-0026）。
_CANCEL_KEEP_PAT = _re_cancel.compile(
    r"成功取消|状态.*取消|状态变更为已取消|cancelled|已处理|已支付|查询|order_id|"
    r"不应产生|不应下单|不应创建|取消操作应|出餐前|下单时间应早|应取消"
)
_CANCEL_REASON_PAT = _re_cancel.compile(r"取消.*原因|原因应|原因.*涉及")
_CANCEL_CONTENT_REQ_PAT = _re_cancel.compile(
    r"配送地址应为|送达时间应|预计送达|商家评分|评分应在|偏好评分|预算应在|"
    r"应包含.*类菜品|品类|包含.*商品|总金额"
)


def _filter_pure_cancel_rubrics(rubrics: list[str], required_orders: list[dict[str, Any]]) -> list[str]:
    """纯取消任务：只保留取消动作相关 rubric，删除取消原因 / 对被取消订单内容的要求。"""
    if not required_orders or not all(o.get("status") == "cancelled" for o in required_orders):
        return rubrics
    out = []
    for r in rubrics:
        if _CANCEL_KEEP_PAT.search(r):
            out.append(r)
            continue
        if _CANCEL_REASON_PAT.search(r) or _CANCEL_CONTENT_REQ_PAT.search(r):
            continue  # 不可观测 / 逻辑错配，删除
        out.append(r)
    return out


def _order_index_for_rubric(rubric: str) -> int | None:
    """从 rubric 文本判断它针对第几个新建订单（0-based）；无法判断返回 None。"""
    if _re_cancel.search(r"订单1|第一单|第一个订单", rubric):
        return 0
    if _re_cancel.search(r"订单2|第二单|第二个订单", rubric):
        return 1
    if _re_cancel.search(r"订单3|第三单|第三个订单", rubric):
        return 2
    return None


def _repair_self_violating_time_rubrics(
    rubrics: list[str],
    required_orders: list[dict[str, Any]],
) -> None:
    """就地修正期望订单的 delivery_time，使其满足自身的时间 rubric（自洽硬门）。

    合成器有时把期望 delivery_time 设得比 rubric 文本写出的截止/时长更晚，导致任务的
    标准答案违反自己的 rubric（如 0033 rubric 要 35 分钟、期望单 42 分钟；0035 rubric
    要 14:25 前、期望单 14:40）。这里把期望 delivery_time 拉到 deadline 内（留 1 分钟余量），
    保持任务自洽可解，而不是删除时间 rubric（保留时间考察意图）。

    支持两类 rubric 表述：
      - "X分钟内/以内送达"：相对 create_time 的时长上限。
      - "X点Y分之前 / X点半之前"：当天绝对时钟截止。
    详见 docs/analysis/reward0-top10-analysis-20260530.md 续篇（时间零松弛/自违反）与
    docs/analysis/batch-02.md（0033/0035）。
    """
    new_orders = [o for o in required_orders if o.get("status") != "cancelled"]
    if not new_orders:
        return

    def parse_clock(r: str) -> int | None:
        m = _re_cancel.search(r"(\d{1,2})点半", r)
        if m:
            return int(m.group(1)) * 60 + 30
        m = _re_cancel.search(r"(\d{1,2})[点:：](\d{1,2})\s*分?[^0-9]*?(之前|前)", r)
        if m:
            return int(m.group(1)) * 60 + int(m.group(2))
        m = _re_cancel.search(r"(\d{1,2})点[^0-9]*?(之前|前)", r)
        if m:
            return int(m.group(1)) * 60
        return None

    for r in rubrics:
        # Rubrics that already carry an absolute ISO datetime (`YYYY-MM-DD HH:MM:SS`)
        # do not need relative parsing and trigger spurious clock=0 matches against
        # the trailing seconds (`...:00:00之前` → hour=0 → minute=-1 crash). Match
        # both `T` and whitespace separators so ISO-8601 forms also bypass.
        if isinstance(r, str) and _re_cancel.search(r"\d{4}-\d{2}-\d{2}[T\s]+\d{2}:\d{2}:\d{2}", r):
            continue
        idx = _order_index_for_rubric(r)
        targets = [new_orders[idx]] if (idx is not None and idx < len(new_orders)) else (
            new_orders if idx is None else []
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
            # 1) "X分钟内" 时长上限
            md = _re_cancel.search(r"(\d{1,3})\s*分钟[以之]?内", r)
            if md:
                limit = int(md.group(1))
                if (dt - ct).total_seconds() / 60.0 > limit:
                    o["delivery_time"] = (ct + timedelta(minutes=limit - 1)).strftime("%Y-%m-%d %H:%M:%S")
                    dt = datetime.strptime(o["delivery_time"], "%Y-%m-%d %H:%M:%S")
            # 2) 绝对时钟截止
            if ("送达" in r or "送到" in r or "前" in r) and ("分钟" not in r):
                clock = parse_clock(r)
                if clock is not None and clock >= 1:
                    dt_minutes = dt.hour * 60 + dt.minute
                    if dt_minutes >= clock:
                        new_dt = dt.replace(hour=(clock - 1) // 60, minute=(clock - 1) % 60, second=0)
                        if new_dt > ct:  # 仅当仍晚于下单时间才修正，否则任务本就不可解，留待计数门
                            o["delivery_time"] = new_dt.strftime("%Y-%m-%d %H:%M:%S")





def _offset_products(store: dict[str, Any], offset: int, max_count: int) -> list[dict[str, Any]]:
    products = list(store.get("products") or [])
    if not products:
        return []
    start = offset % len(products)
    rotated = products[start:] + products[:start]
    return rotated[:max_count]


def _blueprint_summary(blueprint: dict[str, Any]) -> dict[str, Any]:
    base = blueprint.get("base_context") or {}
    return {
        "context_type": base.get("context_type"),
        "meal_period": base.get("meal_period"),
        "anchor": base.get("anchor"),
        "participants": base.get("participants"),
        "occasion": base.get("occasion"),
        "task_shape": blueprint.get("task_shape"),
        "address_targets": [
            {
                "address_id": target.get("address_id"),
                "anchor": target.get("anchor"),
                "label": target.get("label"),
                "recipient": target.get("recipient"),
                "location": target.get("location"),
            }
            for target in blueprint.get("address_targets", [])
        ],
    }


def _attributes_text(attributes: Any) -> str:
    if isinstance(attributes, str):
        return attributes
    if isinstance(attributes, list):
        if not attributes:
            return ""
        first = attributes[0]
        if isinstance(first, dict):
            return _attributes_text(first)
        return str(first)
    if isinstance(attributes, dict):
        for _k, v in attributes.items():
            if isinstance(v, list) and v:
                return str(v[0])
            return str(v)
        return ""
    return "" if attributes is None else str(attributes)


def _remove_store_product_mentions(instructions: Any, service_db: dict[str, Any]) -> str:
    text = str(instructions or "").strip()
    if not text:
        return ""
    store_names: list[str] = []
    product_names: list[str] = []
    for store in service_db.get("stores", {}).values():
        name = store.get("name")
        if isinstance(name, str) and len(name) > 2:
            store_names.append(name)
        for product in store.get("products", []):
            pname = product.get("name")
            if isinstance(pname, str) and len(pname) > 2:
                product_names.append(pname)
    for name in sorted(product_names, key=len, reverse=True):
        text = text.replace(name, "这道菜")
    for name in sorted(store_names, key=len, reverse=True):
        text = text.replace(name, "这家店")
    return text


def _normalize_rubrics(rubrics: Any) -> list[str] | None:
    """
    把 LLM 返回的 rubrics 归一化为 VitaBench 原版格式：字符串列表。

    兼容 LLM 可能返回的对象格式，例如：
    [{ "criteria": "...", "description": "...", "weight": 0.3 }, ...]

    No-fallback：LLM 未产出可用 rubric 时返回 None，由调用方拒绝该任务。
    """
    if rubrics is None:
        return None
    if not isinstance(rubrics, list):
        return None

    normalized: list[str] = []
    for item in rubrics:
        if isinstance(item, str):
            normalized.append(item)
            continue
        if isinstance(item, dict):
            desc = item.get("description")
            crit = item.get("criteria")
            if isinstance(desc, str) and desc.strip():
                normalized.append(desc)
            elif isinstance(crit, str) and crit.strip():
                normalized.append(crit)
            elif isinstance(desc, str) and isinstance(crit, str) and (desc.strip() or crit.strip()):
                normalized.append(f"{crit}: {desc}".strip(": ").strip())
            else:
                normalized.append("")
            continue

        normalized.append("" if item is None else str(item))

    normalized = [_clean_rubric_list_format(r) for r in normalized]
    normalized = _drop_spec_restate_note_rubrics(normalized)

    if not any(s.strip() for s in normalized):
        return None
    return normalized


def _clean_rubric_list_format(rubric: str) -> str:
    import re
    if not isinstance(rubric, str):
        return rubric
    match = re.search(r"应选择\s*[\[{（(](.+?)[\]})）]", rubric)
    if match:
        items = re.split(r"[,，、'\"\s]+", match.group(1))
        items = [item.strip().strip("'\"") for item in items if item.strip().strip("'\"")]
        if items:
            rubric = rubric[:match.start()] + "应选择" + items[0] + rubric[match.end():]
    rubric = re.sub(r"\[([^\]]{0,80})\]", lambda m: re.split(r"[,，、'\"\s]+", m.group(1).strip())[0].strip("'\"") if m.group(1).strip() else "", rubric)
    rubric = re.sub(r"\{([^\}]{0,80})\}", lambda m: re.split(r"[,，、:：'\"\s]+", m.group(1).strip())[0].strip("'\"") if m.group(1).strip() else "", rubric)
    return rubric


# 商品 attributes 可表达的"可选规格"正向取值。官方 delivery 基准中，这些一律由
# 「产品规格」类 rubric 验证，绝不写进备注类 rubric（备注只留给 attributes 表达不了的
# 内容：餐具、加工方式、配送说明、配料增减、忌口）。合成管线若把这些复述进备注 rubric，
# 会与规格 rubric 双重编码同一需求，导致 agent 选对规格却因未在备注复述被官方 evaluator
# 字面判 false。此处确定性剥离。详见 docs/analysis/note-rubric-spec-restate-finding.md。
_SELECTABLE_SPEC_WORDS = [
    "不辣", "微辣", "中辣", "特辣", "重辣", "变态辣",
    "热饮", "冰镇", "正常冰", "少冰", "去冰", "常温",
    "无糖", "少糖", "半糖", "标准糖", "正常糖",
    "粗面", "细面", "油面", "米粉", "宽粉", "细粉", "粿条",
    "大份", "小份",
]


def _strip_spec_from_note_rubric(rubric: str) -> str:
    """把备注类 rubric 中复述的可选规格剥离掉。

    策略：把"应包含/需要/添加备注"等前缀之后的需求短语按分隔符拆成原子项，
    丢弃属于可选规格（不辣/热饮/粗面/少冰…）的原子项，保留 attributes 表达不了的
    实义项（忌油炸/儿童餐/清淡/餐具/配送…），再重组。

    - 仅作用于含「备注」的 rubric。
    - 仅当能用前缀正则干净切出"需求载荷"时才走拆分重组；**前缀无法匹配时，
      绝不整条删除**（那会丢失合法实义内容，如 0143 的"不添加含芝麻的小料"），
      改为保守地只就地剥离规格词。
    - 走拆分路径时，若所有原子项都是纯规格复述 → 返回空串，由调用方整条删除。
    返回空串表示「该 rubric 应整条删除」。
    """
    import re
    if not isinstance(rubric, str) or "备注" not in rubric:
        return rubric
    if not any(w in rubric for w in _SELECTABLE_SPEC_WORDS):
        return rubric

    # 切出"需求载荷"：备注关键短语之后的部分（去掉句末"的要求/相关要求/等内容"）
    m = re.search(r"(应包含|应当包含|需包含|备注[:：]|添加备注[:：]?|应备注|需要备注|应当备注)", rubric)
    if not m:
        # 前缀不匹配（如"备注必须明确要求…"/"备注修改为…"/"温度应选去冰，且备注…"）：
        # 句式复杂，拆分会丢内容。保守处理：只就地删除规格词，保留其余全部文本。
        return _strip_spec_words_inline(rubric)

    prefix = rubric[: m.end()]
    payload = rubric[m.end():]
    payload = re.sub(r"(的)?(相关)?(要求|内容|说明|信息)。?$", "", payload).strip("，,、。；; ")

    # 拆成原子需求项
    atoms = [a for a in re.split(r"[、，,；;]|及|和|或者|或|与", payload) if a.strip()]
    if not atoms:
        atoms = [payload] if payload.strip() else []

    kept = []
    for a in atoms:
        core = a.strip()
        # 该原子去掉规格词与否定壳后，是否还剩 attributes 表达不了的实义内容
        residue = core
        for w in _SELECTABLE_SPEC_WORDS:
            residue = residue.replace(w, "")
        residue = re.sub(r"(忌|不要|别|不加|不放|要|是|的|份)", "", residue).strip()
        if not residue:
            continue  # 该原子是纯规格复述，丢弃
        # 含实义：保留该原子，但清掉项内复述的规格词（如"儿童不辣"->"儿童"）
        cleaned = core
        for w in _SELECTABLE_SPEC_WORDS:
            cleaned = cleaned.replace(w, "")
        cleaned = re.sub(r"的的+", "的", cleaned)
        cleaned = re.sub(r"是的(?=[一-鿿])", "是", cleaned)  # "必须是的儿童餐"->"必须是儿童餐"
        cleaned = re.sub(r"^(者|的|或|和|及|与)+", "", cleaned)  # 去掉残留的孤立连接词开头
        cleaned = cleaned.strip("的，,、 ")
        if cleaned:
            kept.append(cleaned)

    if not kept:
        return ""  # 整条只是规格复述 -> 删除
    body = "、".join(kept)
    return f"{prefix}{body}"


def _strip_spec_words_inline(rubric: str) -> str:
    """就地删除规格词，保留其余全部文本（用于前缀无法匹配的复杂句式，绝不删整条）。

    边界保护：只在规格词作为"被选取的规格值"出现时删除（其后紧跟标点/连接词/句末，
    或其前为"选/为/是/要/应"等选取动词），避免误伤把规格词当子串的合法用语
    （如"趁热饮用"里的"热饮"、菜名里的"米粉"）。
    """
    import re
    spec_alt = "|".join(re.escape(w) for w in _SELECTABLE_SPEC_WORDS)
    # 规格值边界：词后紧跟标点/连接词/句末，或词前为选取动词
    pat_after = re.compile(rf"(?:{spec_alt})(?=[，,、。；;且和或的]|$)")
    pat_before = re.compile(rf"(?<=[选为是要应])(?:{spec_alt})")
    out = pat_after.sub("", rubric)
    out = pat_before.sub("", out)
    # 清理因删词产生的孤立连接词/重复标点
    out = re.sub(r"(应选择|温度应选择|规格应选择)(?=[，,、。；;且和或]|$)", r"\1适当规格", out)
    out = re.sub(r"[，,、]{2,}", "，", out)
    out = re.sub(r"(，|、)(?=[，、。；;])", "", out)
    out = re.sub(r"或(?=[，,、。；;且]|$)", "", out)
    return out.strip()


def _drop_spec_restate_note_rubrics(rubrics: list[str]) -> list[str]:
    out: list[str] = []
    for r in rubrics:
        new_r = _strip_spec_from_note_rubric(r)
        if isinstance(new_r, str) and new_r.strip():
            out.append(new_r.strip())
        elif "备注" not in (r or ""):
            out.append(r)
        # 备注 rubric 被剥空 -> 丢弃
    return out



def _scenario_profile(profile: dict[str, Any]) -> dict[str, Any]:
    result = {
        key: profile[key]
        for key in [
            "用户id",
            "职业",
            "性别",
            "年龄段",
            "常住地",
            "家庭住址",
            "工作地址",
            "饮食禁忌",
            "家庭情况",
            "性格",
        ]
        if key in profile
    }
    return result


def _visible_profile(profile: dict[str, Any]) -> dict[str, Any]:
    return {
        key: profile.get(key)
        for key in ["职业", "年龄段", "家庭情况", "饮食禁忌", "消费画像"]
    }


def _order_note(
    context: dict[str, Any],
    profile: dict[str, Any],
    product: dict[str, Any],
) -> str:
    participants = set(context.get("participants") or [])
    tags = set(product.get("tags") or [])
    diet = str(profile.get("饮食禁忌") or "")
    if "孩子" in participants and "不辣" in tags:
        return "少放调料"
    if "忌油炸" in diet or "少油" in tags:
        return "少油"
    if context.get("context_type") == "workday_lunch_at_work":
        return ""
    if context.get("context_type") == "breakfast_at_home":
        return "多拿一套餐具"
    return ""


def _category_from_store(store: dict[str, Any]) -> str:
    name = store["name"]
    if "粥" in name:
        return "暖锅热煲/砂锅粥"
    if "咖啡" in name or "茶" in name:
        return "饮品甜点/茶饮"
    if "米线" in name or "粉" in name:
        return "简餐快餐/米粉米线"
    return "简餐快餐/健康餐"


def _rubric_range_prompt(blueprint_or_context: dict[str, Any] | None) -> str:
    if not blueprint_or_context:
        return "每条task的rubrics总数应在4到10条之间。"
    rubric_range = blueprint_or_context.get("rubric_range")
    category_emphasis = blueprint_or_context.get("category_prompt_emphasis", "")
    sub_type_hint = blueprint_or_context.get("sub_type_prompt_hint", "")
    required = blueprint_or_context.get("required_rubric_types", [])
    parts = []
    if rubric_range and len(rubric_range) == 2:
        parts.append(f"每条task的rubrics总数应在{rubric_range[0]}到{rubric_range[1]}条之间。")
    else:
        parts.append("每条task的rubrics总数应在4到10条之间。")
    if required:
        parts.append(f"rubrics必须包含以下类别：{', '.join(required)}。")
    if category_emphasis:
        parts.append(category_emphasis)
    if sub_type_hint:
        parts.append(f"子类型要求：{sub_type_hint}")
    parts.append(_injection_prompt(blueprint_or_context.get("injections")))
    return "\n".join(p for p in parts if p)


def _injection_prompt(injections: dict[str, Any] | None) -> str:
    """Translate the orthogonal injection flags into generation directives."""
    if not isinstance(injections, dict):
        return ""
    directives: list[str] = []
    if injections.get("address_reference"):
        directives.append(
            "配送地址用指代而非完整地址表达（如'送到我家''公司楼下''上次那个地址'），"
            "让模型从画像/历史推断具体地址。"
        )
    if injections.get("semantic_time"):
        directives.append(
            "送达时间用语义表达而非具体时刻（如'午休前吃上''课前送到''加班到点垫一口'），"
            "让模型自己推算时间窗。"
        )
    if injections.get("history_dependency"):
        directives.append(
            "需求依赖历史行为（如'和上次一样''还点那家''按我常点的口味'），"
            "答案应能由user_historical_behaviors推出。"
        )
    if injections.get("store_constraint"):
        directives.append(
            "加入一条商家约束rubric（评分≥X、非连锁、某品牌/榜单），service_db需有满足和不满足的干扰商家。"
        )
    if not directives:
        return ""
    return "本任务的隐含度/约束注入要求：\n- " + "\n- ".join(directives)


def _time_phrasing_clause(blueprint: dict[str, Any] | None) -> str:
    """v7 ETA phrasing constraint. Forces the LLM to choose ONE time-rubric
    template per task (around / window / after / before / minutes_within / any),
    drawn from `blueprint['injections']['time_phrasing']`. The clause ALSO tells
    the LLM exactly what wording to use and how expected delivery_time should
    relate to the rubric, so the cleaner-side gate has something concrete to
    verify.
    """
    inj = (blueprint or {}).get("injections") or {}
    mode = str(inj.get("time_phrasing") or "any")
    if mode == "any" or not mode:
        return ""
    head = "\n本任务时间表达模式（v7 ETA-targeted, 只能用一种且必须遵循）："
    if mode == "around":
        body = (
            "rubric 必须用 'X 点 Y 分左右'/'X 点左右'（不要用'前/之前/后'/'之间'/'分钟内'）。"
            "expected delivery_time 应严格落在该时点 ±4 分钟以内。"
            "instructions 用口语表达（'差不多 X 点送到''X 点左右到就行'），不要写绝对'前/后'。"
        )
    elif mode == "window":
        body = (
            "rubric 必须用 'HH:MM 到 HH:MM 之间' 或 'HH:MM 至 HH:MM 之间' 区间表达"
            "（区间宽度 30-90 分钟）；不要用'之前/之后/分钟内'。"
            "expected delivery_time 严格落在该区间内（不要贴边）。"
            "instructions 用口语表达（'中午 12 到 14 点之间送到''下午 4 点半到 5 点半之间能到都行'）。"
        )
    elif mode == "after":
        body = (
            "rubric 必须用 'HH:MM 之后/起/以后' 下界表达；不要写'之前'。"
            "expected delivery_time 严格 > rubric 时点（5-25 分钟之后）。"
            "instructions 用口语场景表达（'X 点活动结束后再到''X 点开会后吃就行'）。"
        )
    elif mode == "before":
        body = (
            "rubric 用 'HH:MM 之前/前送达' deadline 表达。"
            "expected delivery_time 严格 < rubric 时点（至少留 5 分钟余量）。"
            "instructions 给出明确 deadline 场景。"
        )
    elif mode == "minutes_within":
        body = (
            "rubric 用 'N 分钟内送达' 相对时长表达（N≥30）。"
            "instructions 必须显式写起算锚点（'我现在马上下单，N 分钟内送到''下单后 N 分钟内派送'），"
            "否则 agent 无法判定起算点。"
            "expected delivery_time = create_time + N - 余量分钟。"
        )
    else:
        return ""
    return head + "\n- " + body
