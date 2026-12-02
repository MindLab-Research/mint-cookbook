"""Instore feasibility checking with 5 domain-specific rules (reference-schema aligned).

Checks generated tasks for constraint violations before teacher eval. All rules
read shops via reference schema:
    environment.shops: dict[shop_id, {shop_name, score, location, tags,
                                       enable_book, book_price, enable_reservation,
                                       category, shop_type, distraction_reason,
                                       products: [{product_id, name, price, shop_id,
                                                   tags, quantity, product_type,
                                                   distraction_reason}, ...]}]

Rules:
1. Reservation sanity (reservation_time parses + lies within plausible
   instore hours 06:00-23:59; reference shops do not carry operating_hours,
   so we apply a domain-wide window instead of per-shop)
2. Product inventory closure (required quantity ≤ available, matched by
   shop_name + product_name)
3. State closure (cancel rows reference history_orders by order_id)
4. Shop mode consistency (reservation row → shop has enable_reservation;
   non-reservation row → shop has enable_book; 到综 + reservation allows
   the dual-ledger pattern)
5. Time causality (reservation_time strictly after environment.time)
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from ....core.feasibility_runtime import summarize_feasibility


_INSTORE_HOURS_START = "06:00"
_INSTORE_HOURS_END = "23:59"


def check_instore_feasibility(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Check feasibility of Instore tasks using 5 domain-specific rules.

    Args:
        tasks: List of generated Instore tasks (reference schema).

    Returns:
        {
            # canonical per-task summary (shared shape across domains)
            "total": int, "pass": int, "fail": int,
            "pass_rate": float,                    # per-task: pass / total
            "results": [{task_id, feasible, failures}],
            # instore-specific extras
            "feasibility_pass_rate": float,        # per-CHECK: 1 - failures/(n*rules)
            "feasibility_fail_count": int,         # unique tasks with at least one failure
            "failed_tasks": list[(task_id, rule, reason)],
            "rule_statistics": {rule_name: {"pass": int, "fail": int}},
        }

    Note: ``pass_rate`` (per-task) and ``feasibility_pass_rate`` (per-check) are
    intentionally different numbers; ``feasibility_*`` is the historical instore
    contract and stays unchanged.
    """
    failed_tasks: list[tuple[str, str, str]] = []
    per_task_failures: list[tuple[str, list[str]]] = []
    rule_statistics: dict[str, dict[str, int]] = {
        "reservation_time_window": {"pass": 0, "fail": 0},
        "product_inventory_closure": {"pass": 0, "fail": 0},
        "state_closure": {"pass": 0, "fail": 0},
        "shop_mode_consistency": {"pass": 0, "fail": 0},
        "time_causality": {"pass": 0, "fail": 0},
    }

    rule_funcs = (
        ("reservation_time_window", _check_reservation_time_window),
        ("product_inventory_closure", _check_product_inventory),
        ("state_closure", _check_state_closure),
        ("shop_mode_consistency", _check_shop_mode_consistency),
        ("time_causality", _check_time_causality),
    )

    for task in tasks:
        task_id = task.get("id") or task.get("task_id", "?")
        task_failures: list[str] = []
        for rule_name, fn in rule_funcs:
            violation = fn(task)
            if violation:
                failed_tasks.append((task_id, rule_name, violation))
                rule_statistics[rule_name]["fail"] += 1
                task_failures.append(f"{rule_name}: {violation}")
            else:
                rule_statistics[rule_name]["pass"] += 1
        per_task_failures.append((task_id, task_failures))

    total_checks = len(tasks) * len(rule_funcs)
    total_failures = sum(stat["fail"] for stat in rule_statistics.values())
    # Per-check rate (kept as the historical instore headline number).
    per_check_pass_rate = 1.0 - (total_failures / total_checks) if total_checks > 0 else 1.0

    # Canonical per-task summary (total/pass/fail/pass_rate/results) so the recipe
    # pipeline reads one shape across domains. NOTE: summary["pass_rate"] is
    # per-task and matches feasibility_fail_count; feasibility_pass_rate below is
    # the per-check rate and is intentionally a different number.
    summary = summarize_feasibility(per_task_failures)
    return {
        "feasibility_pass_rate": per_check_pass_rate,
        "feasibility_fail_count": len({tid for tid, _, _ in failed_tasks}),
        "failed_tasks": failed_tasks,
        "rule_statistics": rule_statistics,
        **summary,
    }


# ----- helpers -------------------------------------------------------------


def _required_orders(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Pull required_orders out of the vita-Task schema.

    The task now lives in evaluation_criteria.expected_states[0].required_orders
    (reference vita layout). Falls back to the legacy top-level field for
    backwards compat.
    """
    ec = task.get("evaluation_criteria") or {}
    states = ec.get("expected_states") or []
    if states and isinstance(states[0], dict):
        rows = states[0].get("required_orders") or []
        if isinstance(rows, list):
            return [r for r in rows if isinstance(r, dict)]
    legacy = task.get("required_orders") or []
    return [r for r in legacy if isinstance(r, dict)]


def _row_shop_id(row: dict[str, Any]) -> str:
    """Extract shop_id from either an Order (store_id) or Reservation (shop_id)."""
    return row.get("store_id") or row.get("shop_id") or ""


def _row_is_reservation(row: dict[str, Any]) -> bool:
    return "reservation_id" in row or "reservation_time" in row


def _shops_dict(task: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return the canonical shops dict (shop_id -> shop) or {}.

    Reference schema uses a dict; we tolerate a list for forward-compat.
    """
    raw = (task.get("environment") or {}).get("shops") or {}
    if isinstance(raw, dict):
        return {k: v for k, v in raw.items() if isinstance(v, dict)}
    if isinstance(raw, list):
        out: dict[str, dict[str, Any]] = {}
        for shop in raw:
            if isinstance(shop, dict):
                key = shop.get("shop_id") or shop.get("shop_name") or str(id(shop))
                out[key] = shop
        return out
    return {}


def _shops_by_name(shops: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for shop in shops.values():
        name = shop.get("shop_name") or ""
        if name:
            out[name] = shop
    return out


# ----- rule 1: reservation time window -------------------------------------


def _check_reservation_time_window(task: dict[str, Any]) -> str | None:
    """reservation_time must parse and fall within plausible instore hours.

    Reference shops do not carry operating_hours, so we use a domain-wide
    window (06:00-23:59) instead of per-shop hours. Per-shop windows can be
    revisited if reference adds them later.
    """
    for order in _required_orders(task):
        if not isinstance(order, dict) or "reservation_time" not in order:
            continue
        # Skip cancelled historical rows for the same reason time_causality does:
        # a cancelled booking reflects a past reservation, not a current-turn one.
        if order.get("status") == "cancelled":
            continue
        ts = str(order.get("reservation_time") or "")
        time_part = ts.split()[1] if " " in ts else ts
        # Strip seconds component if present (HH:MM:SS → HH:MM)
        if time_part.count(":") == 2:
            time_part = ":".join(time_part.split(":")[:2])
        try:
            datetime.strptime(time_part, "%H:%M")
        except ValueError:
            return f"reservation_time {ts!r} not parseable as HH:MM[:SS]"
        if not (_INSTORE_HOURS_START <= time_part <= _INSTORE_HOURS_END):
            return (
                f"reservation_time {time_part} outside plausible instore hours "
                f"{_INSTORE_HOURS_START}-{_INSTORE_HOURS_END}"
            )
    return None


# ----- rule 2: product inventory closure -----------------------------------


def _check_product_inventory(task: dict[str, Any]) -> str | None:
    """Required quantity must not exceed advertised inventory.

    Index inventory by (shop_id, product_id). Products with quantity=null are
    unconstrained. Cancel and reservation rows are skipped (only Order rows
    carry products[]).
    """
    shops = _shops_dict(task)
    inventory: dict[tuple[str, str], Any] = {}
    for shop in shops.values():
        sid = shop.get("shop_id") or ""
        for product in shop.get("products") or []:
            if not isinstance(product, dict):
                continue
            pid = product.get("product_id") or ""
            if not pid:
                continue
            qty = product.get("quantity")
            if qty is not None:
                inventory[(sid, pid)] = qty

    for order in _required_orders(task):
        if order.get("status") == "cancelled" or _row_is_reservation(order):
            continue
        sid = _row_shop_id(order)
        for line in order.get("products") or []:
            if not isinstance(line, dict):
                continue
            pid = line.get("product_id") or ""
            qty = line.get("quantity", 1)
            key = (sid, pid)
            if key not in inventory:
                continue
            try:
                if int(qty) > int(inventory[key]):
                    return (
                        f"required quantity {qty} exceeds inventory "
                        f"{inventory[key]} for product_id={pid!r} at shop_id={sid!r}"
                    )
            except (TypeError, ValueError):
                continue
    return None


# ----- rule 3: state closure -----------------------------------------------


def _check_state_closure(task: dict[str, Any]) -> str | None:
    """Cancel sub_types must seed the record each cancel row references.

    Order cancels reference environment.orders by order_id; reservation cancels
    reference environment.reservations by reservation_id. Both ledgers are
    checked — instore cancels can target either, and only seeding orders missed
    cancelled-reservation rows entirely.
    """
    metadata = task.get("_synth_metadata") or task.get("metadata") or {}
    sub_type = metadata.get("sub_type", "")
    environment = task.get("environment") or {}
    seeded_orders = environment.get("orders") or {}
    seeded_reservations = environment.get("reservations") or {}
    required_orders = _required_orders(task)

    if "cancel" not in sub_type:
        return None

    cancelled = [o for o in required_orders if o.get("status") == "cancelled"]
    cancelled_order_ids = {
        o.get("order_id") for o in cancelled if not _row_is_reservation(o)
    }
    cancelled_reservation_ids = {
        o.get("reservation_id") for o in cancelled if _row_is_reservation(o)
    }

    if not seeded_orders and not seeded_reservations:
        return f"sub_type {sub_type} requires seeded environment records but none present"

    if isinstance(seeded_orders, dict):
        order_ids = set(seeded_orders.keys())
    else:
        order_ids = {
            h.get("order_id") for h in seeded_orders if isinstance(h, dict)
        }
    if isinstance(seeded_reservations, dict):
        reservation_ids = set(seeded_reservations.keys())
    else:
        reservation_ids = {
            h.get("reservation_id") for h in seeded_reservations if isinstance(h, dict)
        }

    missing_orders = cancelled_order_ids - order_ids
    if missing_orders:
        return f"cancelled order_id(s) {missing_orders} not seeded into environment.orders"
    missing_reservations = cancelled_reservation_ids - reservation_ids
    if missing_reservations:
        return (
            f"cancelled reservation_id(s) {missing_reservations} "
            "not seeded into environment.reservations"
        )
    return None


# ----- rule 4: shop mode consistency ---------------------------------------


def _check_shop_mode_consistency(task: dict[str, Any]) -> str | None:
    """Each required_order's mode must match its shop's enable_* flags.

    A reservation row → shop must have enable_reservation=True.
    A book/order row (no reservation_id) → shop must have enable_book=True.
    The 到综 + enable_reservation dual-ledger exception lets the same shop
    carry one book row and one reservation row even when enable_book=False.
    """
    shops = _shops_dict(task)
    required_orders = _required_orders(task)

    # Group orders by shop_id so we can detect dual-ledger pattern.
    by_shop: dict[str, list[dict[str, Any]]] = {}
    for o in required_orders:
        if o.get("status") == "cancelled":
            continue
        by_shop.setdefault(_row_shop_id(o), []).append(o)

    for sid, orders in by_shop.items():
        shop = shops.get(sid)
        if shop is None:
            continue
        category = shop.get("category", "")
        enable_reservation = bool(shop.get("enable_reservation"))
        enable_book = bool(shop.get("enable_book"))

        has_reservation_row = any(_row_is_reservation(o) for o in orders)
        has_book_row = any(not _row_is_reservation(o) for o in orders)

        if has_reservation_row and not enable_reservation:
            return f"reservation row at shop {sid!r} but enable_reservation=False"

        if has_book_row:
            if (
                category == "到综"
                and enable_reservation
                and has_reservation_row
            ):
                continue
            if not enable_book:
                return f"book row at shop {sid!r} but enable_book=False"
    return None


# ----- rule 5: time causality ----------------------------------------------


def _check_time_causality(task: dict[str, Any]) -> str | None:
    """reservation_time must be strictly after environment.time.

    Cancelled rows are skipped: a cancelled reservation is a pre-existing
    historical booking the user is undoing this turn, so its reservation_time
    legitimately lies in the past. Only the new (active) reservations the user
    is making now must fall after environment.time. (Same lesson as OTA's
    transport_quantity rule skipping cancelled 旧单.)
    """
    environment = task.get("environment") or {}
    env_time_str = environment.get("time", "")
    if not env_time_str:
        return None
    env_time = _parse_dt(env_time_str)
    if env_time is None:
        return None  # invalid env time format; do not penalise here

    for order in _required_orders(task):
        if not isinstance(order, dict) or "reservation_time" not in order:
            continue
        if order.get("status") == "cancelled":
            continue
        rsv_str = str(order.get("reservation_time") or "")
        rsv_time = _parse_dt(rsv_str)
        if rsv_time is None:
            continue
        if rsv_time <= env_time:
            return f"reservation_time {rsv_str} not strictly after environment.time {env_time_str}"
    return None


def _parse_dt(s: str) -> datetime | None:
    """Accept both 'YYYY-MM-DD HH:MM' and 'YYYY-MM-DD HH:MM:SS'."""
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None
