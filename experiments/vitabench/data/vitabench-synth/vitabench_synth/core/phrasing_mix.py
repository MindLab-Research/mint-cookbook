"""Phrasing_mix infrastructure for expression diversity in task synthesis.

Phrasing_mix adds expression variants within the same sub_type to address specific
failure modes observed in base models (e.g., GLM5.1). Each axis represents a dimension
of linguistic variation targeting known understanding gaps.

Design principle: Keep phrasing axes domain-agnostic in structure but allow
domain-specific instantiation. The sampling mechanism is universal; the concrete
axes are defined per domain (OTA, Instore, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class PhrasingAxis:
    """Defines a single phrasing dimension with weighted variants.

    Each variant represents a different way to express the same semantic constraint.
    Weights determine sampling probability (normalized automatically).
    """
    name: str
    description: str
    variants: dict[str, float]  # variant_name → weight

    def __post_init__(self):
        if not self.variants:
            raise ValueError(f"PhrasingAxis {self.name!r} must have at least one variant")
        total = sum(self.variants.values())
        if total <= 0:
            raise ValueError(f"PhrasingAxis {self.name!r} has non-positive total weight")


def sample_phrasing(axis: PhrasingAxis, rng) -> str:
    """Sample one variant from the axis using weighted random choice.

    Args:
        axis: The phrasing axis to sample from
        rng: Random number generator (numpy.random.Generator or random.Random)

    Returns:
        The sampled variant name (key from axis.variants)
    """
    variants = list(axis.variants.keys())
    weights = list(axis.variants.values())

    # Support both numpy and stdlib random
    if hasattr(rng, 'choices'):
        # stdlib random.Random (has choices method)
        return rng.choices(variants, weights=weights)[0]
    else:
        # numpy Generator (has choice with p parameter)
        total = sum(weights)
        probs = [w / total for w in weights]
        return rng.choice(variants, p=probs)


# ===== OTA Domain Phrasing Axes =====
# Based on GLM5.1 base bad case analysis (60% pass rate, 92.3% rubric hit)
# Target: 60% → 75% by addressing 5 failure modes

OTA_ITINERARY_EXPRESSION = PhrasingAxis(
    name="itinerary_expression",
    description="跨产品行程账本 — 交通、酒店、景点日期依赖的表达方式",
    variants={
        "explicit_sequence": 0.30,      # "先订去程，再根据去程日期订酒店，最后订返程"
        "anchor_date_first": 0.25,      # "论坛 5 月 5 日，我想前一天到"
        "duration_constraint": 0.25,    # "总共玩 4 天，你帮我算返程日期"
        "multi_leg_compare": 0.20,      # "比较 1/22 出发和 1/23 出发哪个总价便宜"
    }
)

OTA_HOTEL_QUANTITY_EXPRESSION = PhrasingAxis(
    name="hotel_quantity_expression",
    description="酒店晚数、房型、房间数量账本 — 说对了但订单漏晚/漏间/房型错",
    variants={
        "per_night_explicit": 0.35,     # "每晚订两间双床房"
        "total_then_split": 0.25,       # "一共 6 间，分三晚"
        "duration_implicit": 0.20,      # "周一到周六住一周"（需推断 6 晚）
        "fallback_room_type": 0.20,     # "三床房，没有就两间双床加一间大床"
    }
)

OTA_TRAVELER_COMPOSITION_EXPRESSION = PhrasingAxis(
    name="traveler_composition_expression",
    description="票型、年龄、同行人数绑定 — 优惠政策当免票，儿童/老人合并成人票",
    variants={
        "explicit_ticket_types": 0.30,  # "买两张成人票、一张儿童票"
        "age_implicit": 0.25,           # "我和爸妈（65 岁）、孩子（8 岁）"
        "role_implicit": 0.25,          # "我们四个大人、两个孩子"
        "avoid_stranger": 0.20,         # "6 个初学者不想和陌生人拼课"（需按容量买足）
    }
)

OTA_PAYMENT_INTENT_EXPRESSION = PhrasingAxis(
    name="payment_intent_expression",
    description="支付状态和取消状态遗漏 — 创建订单忘记支付，口头建议取消没调工具",
    variants={
        "direct_confirm": 0.40,         # "帮我下单并支付"
        "implicit_confirm": 0.30,       # "订好就行"（需推断支付）
        "cancel_explicit": 0.20,        # "把旧票取消掉"
        "modify_implicit": 0.10,        # "改成 7 月 12 号的"（需取消重下）
    }
)

OTA_CONDITIONAL_BRANCH_EXPRESSION = PhrasingAxis(
    name="conditional_branch_expression",
    description="天气/节假日分支执行不稳定 — 查到条件后仍按错误分支执行",
    variants={
        "weather_gate": 0.40,           # "如果第二天下雨就不买票"
        "multi_day_compare": 0.30,      # "查哪天温度最高，那天去青海湖"
        "festival_anchor": 0.20,        # "回程必须在元宵节当天上午"
        "backup_branch": 0.10,          # "晴天去户外，雨天改博物馆"
    }
)

OTA_REASONING_DEPTH_EXPRESSION = PhrasingAxis(
    name="reasoning_depth_expression",
    description="推理深度 — 官方任务常含比较择优/跨约束依赖/隐式推理，而非并列直给约束",
    variants={
        "compare_select": 0.40,    # "选离市政府更近的那家"/"耗时最短的车次"（需在候选中比较）
        "cross_constraint": 0.30,  # "车票若在3点后，酒店就得能延迟到2点退房"（A触发B）
        "implicit_infer": 0.20,    # "爸61妈57，看怎么买票合适"/"预算一般，住经济点"（隐式推理）
        "open_lookup": 0.10,       # "查查安阳有没有封神相关的历史遗址景点"（不给名字，需检索）
    }
)

# Registry for easy lookup
OTA_PHRASING_AXES: dict[str, PhrasingAxis] = {
    "itinerary_expression": OTA_ITINERARY_EXPRESSION,
    "hotel_quantity_expression": OTA_HOTEL_QUANTITY_EXPRESSION,
    "traveler_composition_expression": OTA_TRAVELER_COMPOSITION_EXPRESSION,
    "payment_intent_expression": OTA_PAYMENT_INTENT_EXPRESSION,
    "conditional_branch_expression": OTA_CONDITIONAL_BRANCH_EXPRESSION,
    "reasoning_depth_expression": OTA_REASONING_DEPTH_EXPRESSION,
}


# ===== Instore Domain Phrasing Axes (placeholder for future implementation) =====
# Based on GLM5.1 base bad case analysis (69% pass rate, 93.8% rubric hit)

INSTORE_PURCHASE_RESERVATION_LEDGER = PhrasingAxis(
    name="purchase_reservation_ledger_expression",
    description="买券和预约账本混淆 — 完成预约但没完成套餐购买订单",
    variants={
        "explicit_both": 0.30,          # "买陶艺套餐并预约明天下午"
        "buy_then_book": 0.25,          # "先买券，再约时间"
        "package_implicit": 0.25,       # "温泉 SPA 套餐，晚上 8 点"（需推断买+约）
        "service_category": 0.20,       # "健身体验券，约明天"（到综服务 = 买券+预约）
    }
)

INSTORE_RESERVATION_MODIFY = PhrasingAxis(
    name="reservation_modify_expression",
    description="修改预约时丢失人数 — 改时间没传 customer_count 返回 0 人",
    variants={
        "time_only": 0.40,              # "把预约改到 5 点半"（需推断保留人数）
        "date_only": 0.30,              # "改到周日"（需推断保留时间+人数）
        "explicit_preserve": 0.20,      # "改时间，人数不变"
        "add_person": 0.10,             # "改到 6 点，再加一个人"
    }
)

INSTORE_TIME_REASONING = PhrasingAxis(
    name="time_reasoning_expression",
    description="时间推理过度加 buffer — 用户给出明确推导，GLM 自行加缓冲",
    variants={
        "duration_exact": 0.35,         # "19:00 下班，1 小时到店"（= 20:00）
        "arrival_then_duration": 0.25,  # "17:00 出机场，开车 1 小时"（= 18:00）
        "priority_with_fallback": 0.25, # "优先 11:00，不行就 14:00"
        "operating_hours_gate": 0.15,   # 营业时间检查（12:00 起 → 11:00 不可用）
    }
)

INSTORE_PARTY_SIZE = PhrasingAxis(
    name="party_size_expression",
    description="人数、数量、套餐容量账本 — 到场人数 ≠ 参与人数 ≠ 购券人数",
    variants={
        "explicit_split": 0.30,         # "4 成人、1 幼儿、1 婴儿"（买 5-6 人餐）
        "non_participant": 0.25,        # "老婆不玩只拍照"（卡丁车 2 人，餐 3 人）
        "avoid_stranger_capacity": 0.25,# "6 人不想拼课"（买 8 人班包场）
        "implicit_count": 0.20,         # "我们几个朋友"（需推断人数）
    }
)

INSTORE_STORE_PRODUCT_EVIDENCE = PhrasingAxis(
    name="store_product_evidence_binding",
    description="店铺/商品证据绑定 — GLM 用相邻品类替代、漏查店铺约束/历史线索（bad case 第5类）",
    variants={
        "attribute_filter": 0.30,        # "开业5年以上/有停车场/营业到凌晨3点"（目标命中属性，distractor 差一项）
        "nearest": 0.25,                 # "最近的那家猪脚饭"（目标店坐标必须最近）
        "same_store_multi": 0.25,        # "同一家店的菜品套餐+饮品套餐"（多单必须同 shop_id）
        "history_product_recall": 0.20,  # "上次那家甜品店的水果塔"（历史线索绑定到 shop_id/product_id）
    }
)

INSTORE_PHRASING_AXES: dict[str, PhrasingAxis] = {
    "purchase_reservation_ledger_expression": INSTORE_PURCHASE_RESERVATION_LEDGER,
    "reservation_modify_expression": INSTORE_RESERVATION_MODIFY,
    "time_reasoning_expression": INSTORE_TIME_REASONING,
    "party_size_expression": INSTORE_PARTY_SIZE,
    "store_product_evidence_binding": INSTORE_STORE_PRODUCT_EVIDENCE,
}
