"""OTA blueprint synthesis errors and category specifications.

Defines the 10 sub_types with built-in axes (transport_weights, hotel_weights, etc.)
and phrasing_axes configuration for expression diversity.
"""

from __future__ import annotations


class OTABlueprintSynthesisError(Exception):
    """Raised when OTA blueprint design fails (LLM error, POI unavailable, etc.).

    Unlike delivery which allows fallback, OTA uses hard-reject: any synthesis
    failure raises this exception and the worker skips the task.
    """
    pass


# ===== Category Specifications with Built-in Axes =====
# Each sub_type directly configures its axes weights instead of sampling them independently

CATEGORY_SPECS = {
    # ===== Fresh All Paid (51% benchmark → 47% recipe) =====
    "fresh_standard": {
        "skeleton": "fresh_all_paid",
        "rubric_range": (6, 11),
        "transport_weights": {"none": 30, "train": 50, "flight": 20, "mixed": 0},
        "hotel_weights": {"single_single": 60, "multi_single": 40, "multi_multi": 0, "tour": 0},
        "age_diff_prob": 0.30,
        # Phrasing axes (P0: itinerary, hotel_quantity; P1: payment)
        "phrasing_axes": {
            "itinerary_expression": 0.40,
            "hotel_quantity_expression": 0.50,
            "payment_intent_expression": 0.30,
            "reasoning_depth_expression": 0.35,
        },
    },
    "fresh_multi_branch": {
        "skeleton": "fresh_all_paid",
        "rubric_range": (8, 14),
        "transport_weights": {"none": 25, "train": 45, "flight": 25, "mixed": 5},
        "hotel_weights": {"single_single": 40, "multi_single": 50, "multi_multi": 10, "tour": 0},
        "age_diff_prob": 0.40,
        "force_branch": ["weather", "festival"],  # At least one must trigger
        # Phrasing axes (P0: itinerary, hotel_quantity; P1: payment; P2: conditional_branch)
        "phrasing_axes": {
            "itinerary_expression": 0.40,
            "hotel_quantity_expression": 0.50,
            "payment_intent_expression": 0.30,
            "conditional_branch_expression": 0.80,
            "reasoning_depth_expression": 0.55,
        },
    },
    "fresh_heavy_evidence": {
        "skeleton": "fresh_all_paid",
        "rubric_range": (12, 22),
        "transport_weights": {"none": 15, "train": 35, "flight": 40, "mixed": 10},
        "hotel_weights": {"single_single": 30, "multi_single": 55, "multi_multi": 10, "tour": 5},
        "age_diff_prob": 0.80,
        # Phrasing axes (P0: all; P1: traveler_composition)
        "phrasing_axes": {
            "itinerary_expression": 0.40,
            "hotel_quantity_expression": 0.50,
            "traveler_composition_expression": 0.60,
            "payment_intent_expression": 0.30,
            "reasoning_depth_expression": 0.65,
        },
    },

    # ===== Fresh With History (27% benchmark → 25% recipe) =====
    "history_distractor": {
        "skeleton": "fresh_with_history",
        "rubric_range": (8, 12),
        "transport_weights": {"none": 20, "train": 50, "flight": 25, "mixed": 5},
        "hotel_weights": {"single_single": 50, "multi_single": 40, "multi_multi": 10, "tour": 0},
        "age_diff_prob": 0.35,
        "ini_orders_range": (1, 3),
        # Phrasing axes
        "phrasing_axes": {
            "itinerary_expression": 0.40,
            "hotel_quantity_expression": 0.50,
            "payment_intent_expression": 0.30,
            "reasoning_depth_expression": 0.45,
        },
    },
    "history_referenced": {
        "skeleton": "fresh_with_history",
        "rubric_range": (12, 20),
        "transport_weights": {"none": 10, "train": 45, "flight": 35, "mixed": 10},
        "hotel_weights": {"single_single": 30, "multi_single": 55, "multi_multi": 10, "tour": 5},
        "age_diff_prob": 0.55,
        "ini_orders_range": (4, 8),
        # Phrasing axes (heavier on all axes due to complexity)
        "phrasing_axes": {
            "itinerary_expression": 0.40,
            "hotel_quantity_expression": 0.50,
            "traveler_composition_expression": 0.60,
            "payment_intent_expression": 0.40,
            "reasoning_depth_expression": 0.6,
        },
    },

    # ===== Cancel Then Create (10% benchmark → 10% recipe) =====
    "cancel_simple": {
        "skeleton": "cancel_then_create",
        "rubric_range": (6, 13),
        "transport_weights": {"none": 0, "train": 50, "flight": 40, "mixed": 10},
        "hotel_weights": {"single_single": 40, "multi_single": 50, "multi_multi": 10, "tour": 0},
        "age_diff_prob": 0.30,
        "cancel_pattern_weights": {"same_product_replace": 50, "cross_product_swap": 50},
        # Phrasing axes (cancel requires explicit payment_intent)
        "phrasing_axes": {
            "itinerary_expression": 0.40,
            "hotel_quantity_expression": 0.50,
            "payment_intent_expression": 1.00,  # 100% for cancel scenarios
            "reasoning_depth_expression": 0.4,
        },
    },
    "cancel_complex_trip": {
        "skeleton": "cancel_then_create",
        "rubric_range": (14, 25),
        "transport_weights": {"none": 0, "train": 35, "flight": 45, "mixed": 20},
        "hotel_weights": {"single_single": 25, "multi_single": 60, "multi_multi": 10, "tour": 5},
        "age_diff_prob": 0.55,
        "cancel_pattern_weights": {"expand_with_replace": 100},
        # Phrasing axes (complex cancel needs all)
        "phrasing_axes": {
            "itinerary_expression": 0.40,
            "hotel_quantity_expression": 0.50,
            "traveler_composition_expression": 0.60,
            "payment_intent_expression": 1.00,
            "reasoning_depth_expression": 0.6,
        },
    },

    # ===== Create No Pay (8% benchmark → 12% recipe, uplifted) =====
    "no_pay_partial": {
        "skeleton": "create_no_pay",
        "rubric_range": (8, 16),
        "transport_weights": {"none": 35, "train": 35, "flight": 25, "mixed": 5},
        "hotel_weights": {"single_single": 35, "multi_single": 55, "multi_multi": 8, "tour": 2},
        "age_diff_prob": 0.45,
        "unpaid_product_weights": {"attraction": 60, "flight": 25, "hotel": 15},
        # Phrasing axes (partial payment scenarios need explicit intent)
        "phrasing_axes": {
            "itinerary_expression": 0.40,
            "hotel_quantity_expression": 0.50,
            "payment_intent_expression": 0.80,  # High for no_pay scenarios
            "reasoning_depth_expression": 0.45,
        },
    },
    "no_pay_all": {
        "skeleton": "create_no_pay",
        "rubric_range": (8, 14),
        "transport_weights": {"none": 60, "train": 25, "flight": 15, "mixed": 0},
        "hotel_weights": {"single_single": 30, "multi_single": 60, "multi_multi": 10, "tour": 0},
        "age_diff_prob": 0.30,
        "unpaid_product_weights": {"attraction": 40, "hotel": 35, "flight": 25},
        "ini_orders_range": (3, 6),
        # Phrasing axes (minimal, since GLM can't learn this anyway)
        "phrasing_axes": {
            "payment_intent_expression": 0.50,
            "reasoning_depth_expression": 0.3,
        },
    },

    # ===== Modify Then Pay (4% benchmark → 6% recipe, ×1.5) =====
    "modify_transport_repay": {
        "skeleton": "modify_then_pay",
        "rubric_range": (10, 18),
        "transport_weights": {"none": 0, "flight": 65, "train": 35, "mixed": 0},
        "hotel_weights": {"single_single": 30, "multi_single": 60, "multi_multi": 10, "tour": 0},
        "age_diff_prob": 0.45,
        "modify_target_weights": {"flight": 65, "train": 35},
        # Phrasing axes (modify needs payment intent)
        "phrasing_axes": {
            "itinerary_expression": 0.40,
            "payment_intent_expression": 1.00,  # Always for modify scenarios
            "reasoning_depth_expression": 0.55,
        },
    },
}


def get_category_spec(sub_type: str) -> dict:
    """Get the specification for a given sub_type.

    Args:
        sub_type: The sub_type identifier (e.g., "fresh_heavy_evidence")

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
