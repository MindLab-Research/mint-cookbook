"""Instore blueprint synthesis errors and category specifications.

Defines the 9 sub_types with built-in axes (shop_category_weights, reservation_mode_weights, etc.)
and phrasing_axes configuration for expression diversity targeting GLM5.1 base failure modes.
"""

from __future__ import annotations


class InstoreBlueprintSynthesisError(Exception):
    """Raised when Instore blueprint design fails (LLM error, shop constraint conflict, etc.).

    Unlike delivery which allows fallback, Instore uses hard-reject: any synthesis
    failure raises this exception and the worker skips the task.
    """
    pass


# ===== Category Specifications with Built-in Axes =====
# Based on benchmark distribution analysis (docs/instore-benchmark-distribution-analysis.md)
# Each sub_type directly configures its axes weights and phrasing injection probabilities

CATEGORY_SPECS = {
    # ===== Fresh All Paid (65% benchmark → 60% recipe) =====
    "fresh_simple": {
        "skeleton": "fresh_all_paid",
        "rubric_range": (2, 4),  # benchmark: min=2, max=4, avg=3.6
        "shop_category_weights": {"到综": 50, "到餐": 50},
        "product_count_range": (1, 1),  # Single product
        "reservation_mode_weights": {"book": 30, "reservation": 70},  # Mutually exclusive
        "weather_branch_prob": 0.10,
        # Phrasing_mix (v1 baseline)
        "phrasing_axes": {
            "time_reasoning_expression": 0.30,  # P1: Time reasoning (off-work + 1 hour)
        }
    },
    "fresh_standard": {
        "skeleton": "fresh_all_paid",
        "rubric_range": (5, 6),  # benchmark: min=5, max=6, avg=5.3
        "shop_category_weights": {"到综": 55, "到餐": 45},
        "product_count_range": (2, 3),
        "reservation_mode_weights": {"book": 35, "reservation": 65},
        "weather_branch_prob": 0.30,
        "time_constraint_prob": 0.40,  # Time window constraint
        # Phrasing_mix (v1 with P0 axis)
        "phrasing_axes": {
            "purchase_reservation_ledger_expression": 0.50,  # P0: Buy券+预约 (到综)
            "time_reasoning_expression": 0.40,
            "store_product_evidence_binding": 0.30,  # 第5类: 证据绑定（标准复杂度引入）
        }
    },
    "fresh_complex": {
        "skeleton": "fresh_all_paid",
        "rubric_range": (7, 9),  # benchmark: min=7, max=9, avg=7.6
        "shop_category_weights": {"到综": 45, "到餐": 55},
        "product_count_range": (2, 4),
        "multi_shop_compare_prob": 0.60,  # Multi-shop comparison
        "reservation_mode_weights": {"book": 25, "reservation": 75},
        "weather_branch_prob": 0.50,
        "time_constraint_prob": 0.60,
        "inventory_constraint_prob": 0.30,  # Inventory constraint
        # Phrasing_mix (v1 with all P0+P1 axes - teacher failure pool)
        "phrasing_axes": {
            "purchase_reservation_ledger_expression": 0.70,  # P0: 买券+预约混淆
            "party_size_expression": 0.40,  # P1: 人数/容量账本
            "time_reasoning_expression": 0.50,  # P1: 时间推理
            "store_product_evidence_binding": 0.40,  # 第5类: 多店比较场景天然适配证据绑定
        }
    },

    # ===== Fresh With History (14% benchmark → 16% recipe) =====
    "history_reference": {
        "skeleton": "fresh_with_history",
        "rubric_range": (5, 7),  # benchmark: min=5, max=7, avg=5.6
        "shop_category_weights": {"到综": 50, "到餐": 50},
        "product_count_range": (1, 3),
        "history_order_count_range": (1, 2),
        "history_reference_prob": 1.0,  # Must reference history
        "reservation_mode_weights": {"book": 30, "reservation": 70},
        # Phrasing_mix (v1 with P0 reservation_modify - must have for history scenarios)
        "phrasing_axes": {
            "reservation_modify_expression": 1.0,  # P0: 修改预约丢失人数 (history必有)
            "purchase_reservation_ledger_expression": 0.50,
            "store_product_evidence_binding": 0.50,  # 第5类: 历史召回/同店多单（history 场景天然适配）
        }
    },
    "history_distractor": {
        "skeleton": "fresh_with_history",
        "rubric_range": (4, 4),  # benchmark: min=4, max=4, avg=4.0 (single peak)
        "shop_category_weights": {"到综": 50, "到餐": 50},
        "product_count_range": (1, 2),
        "history_order_count_range": (2, 4),  # More distractors
        "history_reference_prob": 0.0,  # Do NOT reference history
        "reservation_mode_weights": {"book": 35, "reservation": 65},
        # Phrasing_mix (v1 minimal)
        "phrasing_axes": {
            "time_reasoning_expression": 0.30,
        }
    },

    # ===== Cancel Then Create (13% benchmark → 14% recipe) =====
    "cancel_simple": {
        "skeleton": "cancel_then_create",
        "rubric_range": (1, 9),  # benchmark: min=1, max=9, avg=4.4 (high variance)
        "shop_category_weights": {"到综": 50, "到餐": 50},
        "cancel_count_range": (1, 1),
        "product_count_range": (1, 2),
        "reservation_mode_weights": {"book": 30, "reservation": 70},
        "phrasing_axes": {}
    },
    "cancel_multi": {
        "skeleton": "cancel_then_create",
        "rubric_range": (1, 1),  # benchmark: min=1, max=1, avg=1.0 (only 2 samples)
        "shop_category_weights": {"到综": 45, "到餐": 55},
        "cancel_count_range": (2, 3),
        "product_count_range": (2, 4),
        "cross_shop_cancel_prob": 0.40,  # Cross-shop cancel
        "reservation_mode_weights": {"book": 25, "reservation": 75},
        "phrasing_axes": {
            "party_size_expression": 0.30,
        }
    },

    # ===== Create No Pay (8% benchmark → 10% recipe) =====
    "no_pay_partial": {
        "skeleton": "create_no_pay",
        "rubric_range": (4, 6),  # benchmark: min=4, max=6, avg=4.9
        "shop_category_weights": {"到综": 50, "到餐": 50},
        "product_count_range": (2, 3),
        "paid_unpaid_split": 0.5,  # 50% paid, 50% unpaid
        "reservation_mode_weights": {"book": 35, "reservation": 65},
        "phrasing_axes": {}
    },
    "no_pay_all": {
        "skeleton": "create_no_pay",
        "rubric_range": (5, 5),  # benchmark: min=5, max=5, avg=5.0 (only 1 sample)
        "shop_category_weights": {"到综": 50, "到餐": 50},
        "product_count_range": (1, 2),
        "paid_unpaid_split": 0.0,  # All unpaid
        "reservation_mode_weights": {"book": 40, "reservation": 60},
        "phrasing_axes": {}
    },
}


def get_category_spec(sub_type: str) -> dict:
    """Get the specification for a given sub_type.

    Args:
        sub_type: The sub_type identifier (e.g., "fresh_complex")

    Returns:
        The specification dict from CATEGORY_SPECS

    Raises:
        KeyError: If sub_type is not recognized
    """
    if sub_type not in CATEGORY_SPECS:
        raise KeyError(
            f"Unknown sub_type {sub_type!r}. "
            f"Available: {sorted(CATEGORY_SPECS.keys())}"
        )
    return CATEGORY_SPECS[sub_type]


def validate_reservation_mode(spec: dict) -> None:
    """Validate that reservation_mode_weights are properly configured.

    Args:
        spec: The category specification dict

    Raises:
        InstoreBlueprintSynthesisError: If both book and reservation have non-zero weights
            without proper mutual exclusion logic
    """
    reservation_weights = spec.get("reservation_mode_weights", {})
    book_weight = reservation_weights.get("book", 0)
    reservation_weight = reservation_weights.get("reservation", 0)

    if book_weight > 0 and reservation_weight > 0:
        # This is OK - the weights are for sampling one mode, not enabling both
        # The actual sampling logic should use weighted choice, not independent Bernoulli
        pass
    elif book_weight == 0 and reservation_weight == 0:
        raise InstoreBlueprintSynthesisError(
            f"reservation_mode_weights must have at least one non-zero weight: {reservation_weights}"
        )
