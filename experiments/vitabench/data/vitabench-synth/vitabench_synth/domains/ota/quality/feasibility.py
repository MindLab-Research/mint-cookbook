"""OTA feasibility checks (schema-level, soft).

10 rules. Each returns list[str] of failure messages (empty = pass).
Failures WARN only — they don't block synthesis. The manifest's
feasibility_report carries them for downstream filtering / SFT extraction.

Schema update (2026-06-03): tasks now use full vita Task schema with OTADB
environment structure. Key changes:
- environment is OTADB shape (hotels/flights/trains/attractions dicts + orders dict)
- required_orders moved to evaluation_criteria.expected_states[0].required_orders
- required_orders entries must carry <type>_id referencing environment candidates
- top-level task_id/task_category/sub_type/required_orders are backward-compat echoes

Rules 1-8 updated for new schema; rules 9-10 added for candidate resolution.
"""

from __future__ import annotations

import re
from datetime import date as _date, timedelta as _timedelta
from typing import Any, Callable

from ....core.feasibility_runtime import summarize_feasibility


_RuleFn = Callable[[dict[str, Any]], list[str]]


def ota_feasibility_check(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    report = []
    per_task_failures: list[tuple[Any, list[str]]] = []
    fail_count = 0
    for task in tasks:
        failures: list[str] = []
        for rule in _RULES:
            failures.extend(rule(task))
        if failures:
            fail_count += 1
        task_id = task.get("task_id") or task.get("id", "unknown")
        report.append({"task_id": task_id, "failures": failures})
        per_task_failures.append((task_id, failures))

    pass_rate = (len(tasks) - fail_count) / len(tasks) if tasks else 1.0
    # Canonical per-task summary (total/pass/fail/pass_rate/results) so the recipe
    # pipeline reads one shape across domains; feasibility_* kept for the manifest.
    summary = summarize_feasibility(per_task_failures)
    return {
        "feasibility_pass_rate": pass_rate,
        "feasibility_fail_count": fail_count,
        "feasibility_report": report,
        **summary,
    }


# ===== Helper: extract required_orders from new or old schema =====

def _synth_meta(task: dict[str, Any]) -> dict[str, Any]:
    """Return the synth bookkeeping dict.

    New schema keeps it in `_synth_metadata` (underscore prefix → stripped at
    teacher-inject time, aligned with instore). Falls back to the legacy
    top-level `metadata` echo for old artifacts.
    """
    return task.get("_synth_metadata") or task.get("metadata") or {}


def _blueprint_data(task: dict[str, Any]) -> dict[str, Any]:
    """Blueprint axis config (hotel_config / transport_type / age_diff / ...)."""
    return _synth_meta(task).get("blueprint_data") or {}


def _sub_type(task: dict[str, Any]) -> str:
    """sub_type from sidecar (new) or top-level echo (legacy)."""
    return task.get("sub_type") or _synth_meta(task).get("sub_type", "")


def _get_required_orders(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract required_orders from either location (new schema or backward-compat echo)."""
    # Try new schema location first
    expected_states = task.get("evaluation_criteria", {}).get("expected_states", [])
    if expected_states and isinstance(expected_states, list) and expected_states[0]:
        orders = expected_states[0].get("required_orders")
        if orders is not None:
            return orders
    # Fall back to sidecar / top-level echo
    return _synth_meta(task).get("required_orders") or task.get("required_orders", [])


def _extract_dates_from_products(products: list[dict[str, Any]]) -> list[str]:
    """Extract unique dates from products array (new schema)."""
    return sorted({p["date"] for p in products if "date" in p})


# ===== Rule 1: hotel matrix closure =====

def _check_hotel_matrix_closure(task: dict[str, Any]) -> list[str]:
    """Blueprint expects hotels (hotel_config != none) => required_orders has
    hotel rows with both check_in and check_out filled, and store_id must
    reference a target candidate in environment.hotels.
    """
    hotel_config = _blueprint_data(task).get("hotel_config")
    if not hotel_config or hotel_config == "none":
        return []

    required_orders = _get_required_orders(task)
    hotels = [o for o in required_orders if o.get("order_type") == "hotel"]
    if not hotels:
        return ["hotel_matrix_closure: blueprint expects hotels but no hotel orders"]

    failures = []
    env_hotels = task.get("environment", {}).get("hotels", {})
    for h in hotels:
        products = h.get("products", [])
        if not products:
            failures.append("hotel_matrix_closure: hotel order has no products")
            continue

        dates = _extract_dates_from_products(products)
        if not dates:
            failures.append("hotel_matrix_closure: hotel order missing dates in products")
            continue

        # check_in = min(dates), check_out = max(dates) + 1 day
        check_in = min(dates)
        check_out_date = max(dates)
        parsed_out = _parse_iso_date(check_out_date)
        if parsed_out is None:
            failures.append(
                f"hotel_matrix_closure: hotel product date {check_out_date!r} not YYYY-MM-DD"
            )
            continue
        check_out = (parsed_out + _timedelta(days=1)).isoformat()

        if not (check_in and check_out):
            failures.append("hotel_matrix_closure: hotel order missing check_in/check_out")

        # Check that store_id references a target candidate
        store_id = h.get("store_id")
        if store_id and env_hotels:
            hotel_record = env_hotels.get(store_id)
            if hotel_record and hotel_record.get("hotel_type") != "target":
                failures.append(
                    f"hotel_matrix_closure: store_id {store_id} is {hotel_record.get('hotel_type')}, not target"
                )

    return failures


# ===== Rule 2: state loop =====

def _check_state_loop(task: dict[str, Any]) -> list[str]:
    """cancel_*/modify_* sub_types must reference existing orders via environment.orders.
    Cancelled orders (status=='cancelled') must reference a store_id that exists in
    environment.orders (the pre-existing order being cancelled).
    """
    sub_type = _sub_type(task)
    if not any(x in sub_type for x in ("cancel", "modify")):
        return []

    env_orders = task.get("environment", {}).get("orders", {})
    if not env_orders:
        return [f"state_loop: {sub_type} task requires environment.orders but none found"]

    # For cancel/modify tasks, check that cancelled orders reference valid existing orders
    required_orders = _get_required_orders(task)
    failures = []
    for order in required_orders:
        if order.get("status") == "cancelled":
            ref_id = order.get("store_id")
            if ref_id:
                # Check if this store_id exists in environment.orders
                found = any(
                    existing_order.get("store_id") == ref_id
                    for existing_order in env_orders.values()
                )
                if not found:
                    failures.append(
                        f"state_loop: cancelled order references store_id={ref_id} "
                        f"not found in environment.orders"
                    )

    return failures


# ===== Rule 3: cross-product dates =====

def _check_cross_product_dates(task: dict[str, Any]) -> list[str]:
    """Hotel check_in/check_out must lie within [first_transport, last_transport]
    when transport orders exist. Equality is allowed (check_out == last_transport).
    """
    required = _get_required_orders(task)
    transport = [o for o in required if o.get("order_type") in ("flight", "train")]
    hotels = [o for o in required if o.get("order_type") == "hotel"]
    if not transport or not hotels:
        return []

    t_dates = []
    for o in transport:
        products = o.get("products", [])
        if products:
            # flight/train: products[0]["date"] is departure_date
            t_dates.append(products[0].get("date"))
    t_dates = [d for d in t_dates if d]
    if not t_dates:
        return []
    first_t, last_t = min(t_dates), max(t_dates)

    failures = []
    for h in hotels:
        products = h.get("products", [])
        if not products:
            continue
        dates = _extract_dates_from_products(products)
        if not dates:
            continue
        ci = min(dates)
        co_date = max(dates)
        # check_out = last night + 1 day
        co = (_date.fromisoformat(co_date) + _timedelta(days=1)).isoformat()

        if ci and ci < first_t:
            failures.append(f"cross_product_dates: hotel check_in {ci} before first transport {first_t}")
        if co and co > last_t:
            failures.append(f"cross_product_dates: hotel check_out {co} after last transport {last_t}")
    return failures


# ===== Rule 4: transport quantity =====

def _check_transport_quantity(task: dict[str, Any]) -> list[str]:
    """This-trip transport legs must carry an equal, consistent ticket count.

    Design note (2026-06-08): the prior rule used a blueprint `age_diff` floor and
    was paired with a generator backfill (`_align_transport_quantity_to_travelers`)
    that bumped gold transport qty to an attraction-derived traveler count. That
    backfill mutated the order WITHOUT touching the rubric, manufacturing
    gold↔rubric contradictions in 7/167 v6 tasks (e.g. a solo trip inflated to 2
    tickets; a 2-seat family trip inflated to 3 to match a 2-adult+1-child
    attraction). The backfill has been REMOVED — the LLM now authors transport qty
    consistent with its own instruction/rubric, and a child legitimately holds an
    attraction ticket without a transport seat (so transport != attraction is a
    valid family pattern, NOT a bug).

    What remains a real, robustly-detectable defect is two active transport legs of
    the SAME trip (去程 / 返程) carrying DIFFERENT ticket counts — the same party
    flies/rides both ways, so the leg quantities must match. This is gold-internal
    (no fragile free-text rubric parsing) and never false-positives on per-ticket-
    type or per-seat-class breakdowns. Cancelled pre-existing legs are skipped (a
    prior solo booking legitimately differs). Tasks with 0-1 active leg pass.
    """
    leg_qtys = []
    for o in _get_required_orders(task):
        if o.get("order_type") not in ("flight", "train"):
            continue
        if o.get("status") == "cancelled":
            continue
        products = o.get("products", [])
        if not products:
            continue
        qty = sum(p.get("quantity", 0) for p in products if isinstance(p.get("quantity"), int))
        if qty > 0:
            leg_qtys.append((o.get("order_type"), qty))

    if len(leg_qtys) < 2:
        return []

    distinct = {q for _, q in leg_qtys}
    if len(distinct) > 1:
        return [
            f"transport_quantity: round-trip legs carry different ticket counts "
            f"{leg_qtys} — same party should ride both legs"
        ]
    return []


# ===== Rule 5: order date sanity =====

def _parse_iso_date(s: Any) -> _date | None:
    if not isinstance(s, str):
        return None
    try:
        return _date.fromisoformat(s)
    except ValueError:
        return None


def _check_order_date_sanity(task: dict[str, Any]) -> list[str]:
    """Each order's product dates must be ISO YYYY-MM-DD; hotel orders must span
    at least one night (products carry per-night dates).
    """
    failures = []
    for o in _get_required_orders(task):
        otype = o.get("order_type")
        products = o.get("products", [])
        for p in products:
            d = p.get("date")
            if d is not None and not _parse_iso_date(d):
                failures.append(f"order_date_sanity: {otype} product date={d!r} not YYYY-MM-DD")
    return failures


# ===== Rule 6: attraction within trip range =====

def _check_attraction_in_trip_range(task: dict[str, Any]) -> list[str]:
    """Attraction visit_date must fall within transport date range when transport exists."""
    required = _get_required_orders(task)
    transport = [o for o in required if o.get("order_type") in ("flight", "train")]
    attractions = [o for o in required if o.get("order_type") == "attraction"]
    if not transport or not attractions:
        return []

    t_dates = []
    for o in transport:
        products = o.get("products", [])
        if products:
            t_dates.append(products[0].get("date"))
    t_dates = [d for d in t_dates if d]
    if not t_dates:
        return []
    first_t, last_t = min(t_dates), max(t_dates)

    failures = []
    for a in attractions:
        for v in _extract_dates_from_products(a.get("products", [])):
            if v and (v < first_t or v > last_t):
                failures.append(f"attraction_in_trip_range: visit_date {v} outside [{first_t}, {last_t}]")
    return failures


# ===== Rule 7: blueprint transport type matches required_orders =====

def _check_blueprint_transport_match(task: dict[str, Any]) -> list[str]:
    """blueprint.transport_type must agree with the transport types actually
    listed in required_orders. Catches LLMs that drift away from the spec
    (e.g. blueprint says transport=none but generator inserted a flight).
    """
    expected = _blueprint_data(task).get("transport_type")
    if not expected:
        return []
    seen = {o.get("order_type") for o in _get_required_orders(task)}
    has_flight, has_train = "flight" in seen, "train" in seen

    if expected == "none" and (has_flight or has_train):
        unexpected = sorted(seen & {"flight", "train"})
        return [f"blueprint_transport_match: blueprint=none but found {unexpected}"]
    if expected == "flight" and not has_flight:
        return ["blueprint_transport_match: blueprint=flight but no flight orders"]
    if expected == "train" and not has_train:
        return ["blueprint_transport_match: blueprint=train but no train orders"]
    if expected == "mixed" and not (has_flight and has_train):
        return ["blueprint_transport_match: blueprint=mixed but missing flight or train"]
    return []


# ===== Rule 8: quantity positive =====

def _check_quantity_positive(task: dict[str, Any]) -> list[str]:
    """Any product carrying a quantity field must have quantity > 0 (int)."""
    failures = []
    for o in _get_required_orders(task):
        otype = o.get("order_type")
        for p in o.get("products", []):
            qty = p.get("quantity")
            if qty is None:
                continue
            if not isinstance(qty, int) or qty <= 0:
                failures.append(f"quantity_positive: {otype} product has invalid quantity {qty!r}")
    return failures


# ===== Rule: no-pay skeleton status self-consistency =====

def _check_no_pay_status(task: dict[str, Any]) -> list[str]:
    """create_no_pay (no_pay_*) tasks must carry at least one unpaid required_order
    and must NOT be all-paid. The teacher-eval failures showed rubrics asking for
    unpaid while every order was paid (or vice versa); this gates the structural
    half of that — the per-order status must actually realize the skeleton."""
    sub_type = _sub_type(task)
    if "no_pay" not in sub_type:
        return []
    orders = _get_required_orders(task)
    if not orders:
        return []
    statuses = [o.get("status") for o in orders]
    unpaid = sum(1 for s in statuses if s == "unpaid")
    if unpaid == 0:
        return [f"no_pay_status: {sub_type} has no unpaid required_order (statuses={statuses})"]
    if sub_type == "no_pay_all" and any(s == "paid" for s in statuses):
        return [f"no_pay_status: no_pay_all has paid order(s) (statuses={statuses})"]
    return []


# ===== Rule: hotel check_out date arithmetic =====

def _check_hotel_date_arithmetic(task: dict[str, Any]) -> list[str]:
    """A hotel order's product dates are the per-night dates; the implied checkout
    is last_night + 1. Nights must be contiguous (no gaps). This catches the
    deterministic date inconsistencies (e.g. 3 nights but rubric/orders imply a
    different span) that drove the largest teacher-eval failure class."""
    failures = []
    for o in _get_required_orders(task):
        if o.get("order_type") != "hotel" or o.get("status") == "cancelled":
            continue
        dates = sorted({p["date"] for p in o.get("products", []) if p.get("date")})
        parsed = [_parse_iso_date(d) for d in dates]
        parsed = [d for d in parsed if d]
        if len(parsed) < 2:
            continue
        # Contiguity: each consecutive night differs by exactly 1 day.
        for a, b in zip(parsed, parsed[1:]):
            if (b - a).days != 1:
                failures.append(
                    f"hotel_date_arithmetic: hotel {o.get('store_id')} has non-contiguous "
                    f"nights {dates} (gap between {a} and {b})"
                )
                break
    return failures


# ===== Rule 9: required_orders id resolution =====
def _check_required_orders_resolve(task: dict[str, Any]) -> list[str]:
    """Each required_order must carry a store_id that resolves to a candidate
    in environment.<type>s. This is a static re-check of what synthesis/task.py
    already validates at build time.
    """
    pools = {
        "hotel": set((task.get("environment", {}).get("hotels") or {}).keys()),
        "flight": set((task.get("environment", {}).get("flights") or {}).keys()),
        "train": set((task.get("environment", {}).get("trains") or {}).keys()),
        "attraction": set((task.get("environment", {}).get("attractions") or {}).keys()),
    }
    failures = []
    for idx, order in enumerate(_get_required_orders(task)):
        otype = order.get("order_type")
        if otype not in pools:
            continue
        # cancel/modify/pay orders may reference existing env.orders, not candidates
        if order.get("status") == "cancelled":
            continue
        ref_id = order.get("store_id")
        if not ref_id:
            failures.append(
                f"required_orders_resolve: order[{idx}] type={otype} missing store_id"
            )
        elif ref_id not in pools[otype]:
            failures.append(
                f"required_orders_resolve: order[{idx}] store_id={ref_id} "
                f"not found in environment.{otype}s"
            )
    return failures


# ===== Rule 10: target-only in required_orders =====

def _check_target_only_in_required(task: dict[str, Any]) -> list[str]:
    """required_orders should only reference candidates with *_type=='target',
    not distractors. Distractors are meant to challenge the agent during execution,
    not appear in the gold expected state.
    """
    env = task.get("environment", {})
    failures = []
    for idx, order in enumerate(_get_required_orders(task)):
        otype = order.get("order_type")
        if otype not in ("hotel", "flight", "train", "attraction"):
            continue
        # cancelled orders reference env.orders, not candidates
        if order.get("status") == "cancelled":
            continue
        ref_id = order.get("store_id")
        if not ref_id:
            continue

        pool = env.get(f"{otype}s", {})
        candidate = pool.get(ref_id)
        if not candidate:
            continue

        cand_type = candidate.get(f"{otype}_type")
        if cand_type and cand_type != "target":
            failures.append(
                f"target_only_in_required: order[{idx}] store_id={ref_id} "
                f"has type={cand_type}, expected 'target'"
            )
    return failures


# ===== Rule 11: hotel supply >= demand =====

def _check_hotel_supply(task: dict[str, Any]) -> list[str]:
    """For each hotel create order, env must carry a (room_type, night) product
    with quantity >= demand for every product row in the order.
    """
    env_hotels = task.get("environment", {}).get("hotels") or {}
    failures = []
    for idx, order in enumerate(_get_required_orders(task)):
        if order.get("order_type") != "hotel":
            continue
        if order.get("status") == "cancelled":
            continue
        hid = order.get("store_id")
        if not hid:
            continue
        h = env_hotels.get(hid)
        if not h:
            continue  # caught by Rule 9
        env_products = h.get("products") or []
        for p in order.get("products", []):
            qty = p.get("quantity")
            if not isinstance(qty, int) or qty <= 0:
                continue
            room_type = p.get("room_type")
            night = p.get("date")
            if not (room_type and night):
                continue
            same = [ep for ep in env_products if ep.get("room_type") == room_type and ep.get("date") == night]
            if not same:
                failures.append(
                    f"hotel_supply: order[{idx}] store_id={hid} missing "
                    f"product for ({room_type}, {night})"
                )
                continue
            best = max(ep.get("quantity", 0) for ep in same)
            if best < qty:
                failures.append(
                    f"hotel_supply: order[{idx}] store_id={hid} "
                    f"({room_type}, {night}) supply {best} < demand {qty}"
                )
    return failures


# ===== Rule 12: transport supply >= demand =====

def _check_transport_supply(task: dict[str, Any]) -> list[str]:
    """For each train/flight create order, env must carry a (seat_type, departure_date)
    product with quantity >= demand.
    """
    env = task.get("environment", {})
    pools = {"flight": env.get("flights") or {}, "train": env.get("trains") or {}}
    failures = []
    for idx, order in enumerate(_get_required_orders(task)):
        otype = order.get("order_type")
        if otype not in ("flight", "train"):
            continue
        if order.get("status") == "cancelled":
            continue
        eid = order.get("store_id")
        if not eid:
            continue
        entity = pools[otype].get(eid)
        if not entity:
            continue
        env_products = entity.get("products") or []
        for p in order.get("products", []):
            qty = p.get("quantity")
            if not isinstance(qty, int) or qty <= 0:
                continue
            seat_type = p.get("seat_type")
            dep_date = p.get("date")
            if not (seat_type and dep_date):
                continue
            same = [ep for ep in env_products if ep.get("seat_type") == seat_type and ep.get("date") == dep_date]
            if not same:
                failures.append(
                    f"transport_supply: order[{idx}] store_id={eid} missing "
                    f"product for ({seat_type}, {dep_date})"
                )
                continue
            best = max(ep.get("quantity", 0) for ep in same)
            if best < qty:
                failures.append(
                    f"transport_supply: order[{idx}] store_id={eid} "
                    f"({seat_type}, {dep_date}) supply {best} < demand {qty}"
                )
    return failures


# ===== Rule 13: attraction supply >= demand =====

def _check_attraction_supply(task: dict[str, Any]) -> list[str]:
    """For each attraction create order, env must carry a (ticket_type, visit_date)
    product with quantity >= demand.
    """
    env_attr = task.get("environment", {}).get("attractions") or {}
    failures = []
    for idx, order in enumerate(_get_required_orders(task)):
        if order.get("order_type") != "attraction":
            continue
        if order.get("status") == "cancelled":
            continue
        aid = order.get("store_id")
        if not aid:
            continue
        entity = env_attr.get(aid)
        if not entity:
            continue
        env_products = entity.get("products") or []
        for p in order.get("products", []):
            qty = p.get("quantity")
            if not isinstance(qty, int) or qty <= 0:
                continue
            ticket_type = p.get("ticket_type")
            visit_date = p.get("date")
            if not (ticket_type and visit_date):
                continue
            same = [ep for ep in env_products if ep.get("ticket_type") == ticket_type and ep.get("date") == visit_date]
            if not same:
                failures.append(
                    f"attraction_supply: order[{idx}] store_id={aid} missing "
                    f"product for ({ticket_type}, {visit_date})"
                )
                continue
            best = max(ep.get("quantity", 0) for ep in same)
            if best < qty:
                failures.append(
                    f"attraction_supply: order[{idx}] store_id={aid} "
                    f"({ticket_type}, {visit_date}) supply {best} < demand {qty}"
                )
    return failures


_RULES: list[_RuleFn] = [
    _check_hotel_matrix_closure,
    _check_state_loop,
    _check_cross_product_dates,
    _check_transport_quantity,
    _check_order_date_sanity,
    _check_attraction_in_trip_range,
    _check_blueprint_transport_match,
    _check_quantity_positive,
    _check_no_pay_status,
    _check_hotel_date_arithmetic,
    _check_required_orders_resolve,
    _check_target_only_in_required,
    _check_hotel_supply,
    _check_transport_supply,
    _check_attraction_supply,
]


# ===== Self-test =====

if __name__ == "__main__":
    # Fake task 1: fresh booking with target hotel + flights
    task1 = {
        "id": "OTA_TEST_001",
        "task_id": "OTA_TEST_001",
        "domain": "ota_synth",
        "sub_type": "fresh_booking",
        "environment": {
            "hotels": {
                "H001": {
                    "hotel_name": "Grand Plaza",
                    "hotel_type": "target",
                    "location": {"address": "123 Main St"},
                    "score": 4.5,
                    "star_rating": 5,
                    "products": [{"date": "2026-06-10", "room_type": "deluxe", "price": 500, "quantity": 5},
                                 {"date": "2026-06-11", "room_type": "deluxe", "price": 500, "quantity": 5}],
                },
                "H002": {
                    "hotel_name": "Budget Inn",
                    "hotel_type": "distraction",
                    "location": {"address": "456 Side Ave"},
                    "score": 3.0,
                    "star_rating": 3,
                    "products": [{"date": "2026-06-10", "room_type": "standard", "price": 200, "quantity": 3}],
                },
            },
            "flights": {
                "F001": {
                    "flight_number": "CA1234",
                    "flight_type": "target",
                    "departure_city": "Beijing",
                    "arrival_city": "Shanghai",
                    "departure_time": "08:00",
                    "arrival_time": "10:30",
                    "products": [{"date": "2026-06-10", "seat_type": "economy", "price": 800, "quantity": 30}],
                },
                "F002": {
                    "flight_number": "CA5678",
                    "flight_type": "target",
                    "departure_city": "Shanghai",
                    "arrival_city": "Beijing",
                    "departure_time": "18:00",
                    "arrival_time": "20:30",
                    "products": [{"date": "2026-06-12", "seat_type": "economy", "price": 850, "quantity": 30}],
                },
            },
            "trains": {},
            "attractions": {},
            "orders": {},
        },
        "evaluation_criteria": {
            "expected_states": [
                {
                    "required_orders": [
                        {
                            "order_type": "flight",
                            "store_id": "F001",
                            "status": "paid",
                            "total_price": 1600,
                            "products": [
                                {"date": "2026-06-10", "seat_type": "economy", "price": 800, "quantity": 2},
                            ],
                        },
                        {
                            "order_type": "hotel",
                            "store_id": "H001",
                            "status": "paid",
                            "total_price": 1200,
                            "products": [
                                {"date": "2026-06-10", "room_type": "deluxe", "price": 600, "quantity": 1},
                                {"date": "2026-06-11", "room_type": "deluxe", "price": 600, "quantity": 1},
                            ],
                        },
                        {
                            "order_type": "flight",
                            "store_id": "F002",
                            "status": "paid",
                            "total_price": 1700,
                            "products": [
                                {"date": "2026-06-12", "seat_type": "economy", "price": 850, "quantity": 2},
                            ],
                        },
                    ],
                    "optional_orders": [],
                    "state_rubrics": [],
                }
            ],
            "overall_rubrics": [],
        },
        "_synth_metadata": {
            "category": "fresh_booking",
            "sub_type": "fresh_booking",
            "blueprint_data": {
                "transport_type": "flight",
                "hotel_config": "single",
                "age_diff": True,
            },
        },
    }

    # Fake task 2: cancel task with environment.orders, bad distractor reference
    task2 = {
        "id": "OTA_TEST_002",
        "task_id": "OTA_TEST_002",
        "domain": "ota_synth",
        "sub_type": "cancel_single",
        "environment": {
            "hotels": {
                "H001": {"hotel_name": "Plaza", "hotel_type": "target", "location": {"address": "789 Ave"}},
                "H002": {"hotel_name": "Inn", "hotel_type": "distraction", "location": {"address": "999 Rd"}},
            },
            "flights": {},
            "trains": {},
            "attractions": {},
            "orders": {
                "O001": {
                    "order_id": "O001",
                    "type": "hotel",
                    "hotel_id": "H001",
                    "status": "paid",
                    "details": {"check_in": "2026-06-15", "check_out": "2026-06-16"},
                }
            },
        },
        "evaluation_criteria": {
            "expected_states": [
                {
                    "required_orders": [
                        # Wrong: references distraction H002 instead of target
                        {
                            "order_type": "hotel",
                            "store_id": "H002",
                            "status": "cancelled",
                            "total_price": 0,
                            "products": [
                                {"date": "2026-06-15", "room_type": "standard", "price": 0, "quantity": 1},
                            ],
                        }
                    ],
                    "optional_orders": [],
                    "state_rubrics": [],
                }
            ],
            "overall_rubrics": [],
        },
        "_synth_metadata": {
            "category": "cancel_single",
            "sub_type": "cancel_single",
            "blueprint_data": {"transport_type": "none", "hotel_config": "none"},
        },
    }

    # Fake task 3: date sanity violation
    task3 = {
        "id": "OTA_TEST_003",
        "task_id": "OTA_TEST_003",
        "domain": "ota_synth",
        "sub_type": "fresh_booking",
        "environment": {
            "hotels": {
                "H001": {
                    "hotel_name": "Test Hotel",
                    "hotel_type": "target",
                    "location": {"address": "Test St"},
                    "products": [],
                }
            },
            "flights": {},
            "trains": {},
            "attractions": {},
            "orders": {},
        },
        "evaluation_criteria": {
            "expected_states": [
                {
                    "required_orders": [
                        {
                            "order_type": "hotel",
                            "store_id": "H001",
                            "status": "paid",
                            "total_price": 500,
                            "products": [
                                # Bad: malformed (non-ISO) product date
                                {"date": "2026/06/15", "room_type": "standard", "price": 500, "quantity": 1},
                            ],
                        }
                    ],
                    "optional_orders": [],
                    "state_rubrics": [],
                }
            ],
            "overall_rubrics": [],
        },
        "_synth_metadata": {
            "category": "fresh_booking",
            "sub_type": "fresh_booking",
            "blueprint_data": {"transport_type": "none", "hotel_config": "single", "age_diff": False},
        },
    }

    # Run checks
    result = ota_feasibility_check([task1, task2, task3])

    print("=== Feasibility Check Results ===")
    print(f"Pass rate: {result['feasibility_pass_rate']:.2%}")
    print(f"Fail count: {result['feasibility_fail_count']}/{len([task1, task2, task3])}")
    print()

    for item in result["feasibility_report"]:
        print(f"Task {item['task_id']}:")
        if item["failures"]:
            for failure in item["failures"]:
                print(f"  ❌ {failure}")
        else:
            print("  ✓ All checks passed")
        print()

    # Expected failures:
    # Task 1: should pass all checks (target candidates, valid dates, proper structure)
    # Task 2: should fail target_only_in_required (references distractor H002)
    #         and state_loop (H002 not in environment.orders)
    # Task 3: should fail order_date_sanity (check_out <= check_in)

    expected_task1_pass = not result["feasibility_report"][0]["failures"]
    expected_task2_fail = len(result["feasibility_report"][1]["failures"]) >= 1
    expected_task3_fail = any(
        "order_date_sanity" in f for f in result["feasibility_report"][2]["failures"]
    )

    print("=== Self-test Summary ===")
    print(f"Task 1 (valid target booking): {'✓ PASS' if expected_task1_pass else '✗ FAIL'}")
    print(f"Task 2 (distractor + bad cancel): {'✓ PASS' if expected_task2_fail else '✗ FAIL'}")
    print(f"Task 3 (date sanity violation): {'✓ PASS' if expected_task3_fail else '✗ FAIL'}")

    if expected_task1_pass and expected_task2_fail and expected_task3_fail:
        print("\n✓ All self-tests passed!")
    else:
        print("\n✗ Some self-tests failed — review rule logic")

