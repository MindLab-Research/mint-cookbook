"""OTA task synthesis: blueprint design + LLM-grounded vita Task assembly.

Two-step flow per task:
1. design_ota_blueprint_with_phrasing(profile, sub_type, rng)
   - sample axes from CATEGORY_SPECS[sub_type] (transport / hotel / age_diff /
     subtype-specific fields like cancel_pattern / unpaid_product / ...)
   - sample phrasing variants from phrasing_axes
2. build_ota_task_with_phrasing(blueprint, environment, llm_client, rng)
   - environment is the *real* candidate pool returned by service_db
     (Gaode-anchored hotels / flights / trains / attractions, plus weather /
     location / user_id / user_historical_behaviors)
   - build (system_prompt, user_payload) where the user payload includes a
     compact summary of the real candidate IDs the LLM must select from
   - call LLMClient.complete_json (hard-reject on any failure)
   - assemble a full vita Task: id / domain / environment / user_scenario /
     instructions / evaluation_criteria.expected_states / message_history
   - validate that every order_id referenced in expected_states resolves to a
     real candidate in environment

Hard-reject only: any LLM failure (no API key, network, JSON parse, budget
exhausted, …) raises RuntimeError; we catch and re-raise as
OTABlueprintSynthesisError so the worker skips this task.
"""

from __future__ import annotations

import random
import re
from datetime import date as _date, timedelta as _timedelta
from typing import Any

from ....core.phrasing_mix import OTA_PHRASING_AXES, sample_phrasing
from .blueprint import CATEGORY_SPECS, OTABlueprintSynthesisError


# ===== Blueprint design =====

def design_ota_blueprint_with_phrasing(
    profile: dict[str, Any],
    sub_type: str,
    rng: random.Random,
) -> dict[str, Any]:
    """Design an OTA blueprint with phrasing variants.

    Returns dict with task_id / category / sub_type / spec_summary /
    phrasing_variant / blueprint_data / profile.
    """
    if sub_type not in CATEGORY_SPECS:
        raise OTABlueprintSynthesisError(
            f"Unknown sub_type {sub_type!r}. "
            f"Available: {sorted(CATEGORY_SPECS.keys())}"
        )

    spec = CATEGORY_SPECS[sub_type]

    phrasing_variant: dict[str, str] = {}
    for axis_name, prob in spec.get("phrasing_axes", {}).items():
        if rng.random() < prob:
            if axis_name not in OTA_PHRASING_AXES:
                raise OTABlueprintSynthesisError(
                    f"Unknown phrasing axis {axis_name!r} in sub_type {sub_type!r}"
                )
            phrasing_variant[axis_name] = sample_phrasing(OTA_PHRASING_AXES[axis_name], rng)

    blueprint_data = _sample_blueprint_from_spec(spec, rng, sub_type)

    return {
        "task_id": f"OTA_{rng.randint(10000000, 99999999)}",
        "category": spec["skeleton"],
        "sub_type": sub_type,
        "spec_summary": spec,
        "phrasing_variant": phrasing_variant,
        "blueprint_data": blueprint_data,
        "profile": profile,
    }


def _sample_blueprint_from_spec(spec: dict[str, Any], rng: random.Random, sub_type: str = "") -> dict[str, Any]:
    transport_weights = spec["transport_weights"]
    transport_type = rng.choices(
        list(transport_weights.keys()), weights=list(transport_weights.values())
    )[0]

    hotel_weights = spec["hotel_weights"]
    hotel_config = rng.choices(
        list(hotel_weights.keys()), weights=list(hotel_weights.values())
    )[0]

    rubric_min, rubric_max = spec["rubric_range"]
    rubric_count = rng.randint(rubric_min, rubric_max)

    age_diff = rng.random() < spec["age_diff_prob"]

    blueprint_data: dict[str, Any] = {
        "transport_type": transport_type,
        "hotel_config": hotel_config,
        "rubric_count": rubric_count,
        "age_diff": age_diff,
        "sub_type": sub_type,
    }

    if "force_branch" in spec:
        blueprint_data["force_branch"] = list(spec["force_branch"])

    if "ini_orders_range" in spec:
        ini_min, ini_max = spec["ini_orders_range"]
        blueprint_data["ini_orders_count"] = rng.randint(ini_min, ini_max)

    if "cancel_pattern_weights" in spec:
        pattern_weights = spec["cancel_pattern_weights"]
        blueprint_data["cancel_pattern"] = rng.choices(
            list(pattern_weights.keys()), weights=list(pattern_weights.values())
        )[0]

    if "unpaid_product_weights" in spec:
        product_weights = spec["unpaid_product_weights"]
        blueprint_data["unpaid_product"] = rng.choices(
            list(product_weights.keys()), weights=list(product_weights.values())
        )[0]

    if "modify_target_weights" in spec:
        target_weights = spec["modify_target_weights"]
        blueprint_data["modify_target"] = rng.choices(
            list(target_weights.keys()), weights=list(target_weights.values())
        )[0]

    return blueprint_data


# ===== Task build (LLM call) =====

def build_ota_task_with_phrasing(
    blueprint: dict[str, Any],
    environment: dict[str, Any],
    llm_client: Any,
    rng: random.Random,
) -> dict[str, Any]:
    """Build a full vita Task from the blueprint + Gaode-anchored environment.

    `environment` must be the dict returned by build_ota_service_db; the LLM
    is shown a compact summary of its candidate IDs and required to bind the
    task's expected_states.required_orders to real (hotel|flight|train|
    attraction)_id values plus product_id values from those candidates.
    """
    phrasing_variant = blueprint["phrasing_variant"]
    blueprint_data = blueprint["blueprint_data"]

    candidate_summary = _summarize_candidates(environment)

    system_prompt = _build_system_prompt(phrasing_variant, blueprint["category"])
    user_payload = _build_user_payload(
        blueprint, blueprint_data, phrasing_variant, candidate_summary, environment,
    )

    try:
        llm_response = llm_client.complete_json(
            system_prompt=system_prompt, user_payload=user_payload,
        )
    except Exception as exc:
        raise OTABlueprintSynthesisError(
            f"LLM call failed for task {blueprint['task_id']}: {exc}"
        ) from exc

    if not isinstance(llm_response, dict):
        raise OTABlueprintSynthesisError(
            f"LLM returned non-dict response for task {blueprint['task_id']}: "
            f"{type(llm_response).__name__}"
        )

    instructions = llm_response.get("instructions", "")
    rubrics = llm_response.get("rubrics", [])
    intents = llm_response.get("required_orders", [])

    # Validate intents (still using old schema for LLM simplicity)
    _validate_required_orders_resolve(
        required_orders=intents,
        environment=environment,
        task_id=blueprint["task_id"],
    )

    # Rectify env supply against gold demand BEFORE expansion
    # Sampler in service_db draws hotel rooms qty in [1,6]; LLM may demand more,
    # leaving the task literally unsolvable in env terms. Bump matching products
    # (and inject missing (key, date) cells) so every required_order is feasible.
    _rectify_env_supply_for_orders(environment, intents)

    # Expand intents to full 14-field orders with multi-row products
    user_id = environment.get("user_id", "U000000")
    required_orders = _expand_to_full_orders(
        intents=intents,
        environment=environment,
        task_id=blueprint["task_id"],
        user_id=user_id,
        rng=rng,
        age_diff=bool(blueprint_data.get("age_diff", False)),
    )

    # Clean up private fields before returning environment
    for order in environment.get("orders", {}).values():
        order.pop("_reference_marker", None)

    # Bug1 guard: a reasoning task must not name the NEW target 车次/航班号 in the
    # instruction (would degenerate into copy-the-answer). Reject if it does so
    # the worker skips and re-samples.
    _assert_no_target_transport_leak(
        instructions=instructions,
        required_orders=required_orders,
        environment=environment,
        reasoning_depth=(phrasing_variant or {}).get("reasoning_depth_expression"),
        task_id=blueprint["task_id"],
    )
    # Bug1 guard (ticket types): on ticket-inference axes the instruction must not
    # spell out the resolved 票型 (would degenerate into copy-the-answer).
    _assert_no_ticket_type_leak(
        instructions=instructions,
        traveler_axis=(phrasing_variant or {}).get("traveler_composition_expression"),
        task_id=blueprint["task_id"],
    )

    # Bug3 fix: if gold has paid orders but no rubric asserts payment status,
    # inject one so an agent cannot create-but-not-pay and still score reward==1.
    rubrics = _ensure_payment_rubric(required_orders, rubrics, blueprint["task_id"])

    expected_states = _build_expected_states(required_orders, rubrics, environment)

    task = {
        "id": blueprint["task_id"],
        "domain": "ota",
        "environment": environment,
        "user_scenario": {
            "user_profile": _scenario_profile(blueprint.get("profile") or {}),
        },
        "instructions": instructions,
        "evaluation_criteria": {
            "expected_states": expected_states,
            "overall_rubrics": rubrics,
        },
        "message_history": [],
        # Synth bookkeeping kept off the wire (underscore prefix → stripped at
        # teacher-inject time). feasibility + the merge step read these; aligned
        # with the instore `_synth_metadata` convention.
        "_synth_metadata": {
            "category": blueprint["category"],
            "sub_type": blueprint["sub_type"],
            "phrasing_variant": phrasing_variant,
            "blueprint_data": blueprint_data,
            "rubrics": rubrics,
            "required_orders": required_orders,
        },
    }
    _validate_ota_task(task)
    return task


# ===== Candidate summary (compact view fed to LLM) =====

def _summarize_candidates(env: dict[str, Any]) -> dict[str, Any]:
    """Compact, deterministic summary of the candidate pools.

    The full Gaode-anchored environment carries hundreds of product rows; we
    flatten it to id-level metadata the LLM can keep in working memory while
    still being able to reference real ids in expected_states. Products are
    summarized by (date, type, price_range) rather than enumerated row by row.
    """
    out: dict[str, Any] = {}

    hotels = env.get("hotels") or {}
    if hotels:
        out["hotels"] = []
        for hid, h in hotels.items():
            prices = [p["price"] for p in h.get("products", [])]
            dates = sorted({p["date"] for p in h.get("products", [])})
            room_types = sorted({p["room_type"] for p in h.get("products", [])})
            out["hotels"].append({
                "hotel_id": hid,
                "hotel_name": h["hotel_name"],
                "type": h.get("hotel_type"),
                "address": h["location"]["address"],
                "score": h.get("score"),
                "star_rating": h.get("star_rating"),
                "room_types": room_types,
                "dates": dates,
                "price_range": [min(prices), max(prices)] if prices else None,
            })

    flights = env.get("flights") or {}
    if flights:
        out["flights"] = []
        for fid, f in flights.items():
            seats = sorted({p["seat_type"] for p in f.get("products", [])})
            dates = sorted({p["date"] for p in f.get("products", [])})
            out["flights"].append({
                "flight_id": fid,
                "flight_number": f["flight_number"],
                "type": f.get("flight_type"),
                "departure_city": f["departure_city"],
                "arrival_city": f["arrival_city"],
                "departure_time": f["departure_time"],
                "arrival_time": f["arrival_time"],
                "seat_types": seats,
                "dates": dates,
            })

    trains = env.get("trains") or {}
    if trains:
        out["trains"] = []
        for tid, t in trains.items():
            seats = sorted({p["seat_type"] for p in t.get("products", [])})
            dates = sorted({p["date"] for p in t.get("products", [])})
            out["trains"].append({
                "train_id": tid,
                "train_number": t["train_number"],
                "type": t.get("train_type"),
                "departure_city": t["departure_city"],
                "arrival_city": t["arrival_city"],
                "departure_time": t["departure_time"],
                "arrival_time": t["arrival_time"],
                "seat_types": seats,
                "dates": dates,
            })

    attractions = env.get("attractions") or {}
    if attractions:
        out["attractions"] = []
        for aid, a in attractions.items():
            ticket_types = sorted({p["ticket_type"] for p in a.get("products", [])})
            dates = sorted({p["date"] for p in a.get("products", [])})
            out["attractions"].append({
                "attraction_id": aid,
                "attraction_name": a["attraction_name"],
                "type": a.get("attraction_type"),
                "address": a["location"]["address"],
                "ticket_types": ticket_types,
                "dates": dates,
                "ticket_price": a.get("ticket_price"),
            })

    orders = env.get("orders") or {}
    if orders:
        out["existing_orders"] = []
        for oid, o in orders.items():
            out["existing_orders"].append({
                "order_id": oid,
                "order_type": o["order_type"],
                "status": o["status"],
                "store_id": o.get("store_id"),
                "total_price": o.get("total_price"),
                "create_time": o.get("create_time"),
                "products": o.get("products", []),
                "is_trip_related": o.get("_reference_marker") == "trip_related",
            })

    out["weather"] = env.get("weather") or []
    return out


# ===== Intent expansion to full orders =====

def _expand_to_full_orders(
    intents: list[dict[str, Any]],
    environment: dict[str, Any],
    task_id: str,
    user_id: str,
    rng: random.Random,
    age_diff: bool = False,
) -> list[dict[str, Any]]:
    """Expand LLM intent representation to official 14-field orders with multi-row products.

    LLM outputs "intents" (type, *_id, room_types/seat_type/ticket_types, dates, quantity,
    status, action) to keep prompts simple. This function deterministically expands them
    to official vita schema with proper product_id resolution from env pools.

    Official products expansion rules (verified from reference):
    - hotel: (nights × room_types) rows, each {product_id, price, quantity, date, room_type}
    - flight: 1 row, {product_id, price, quantity, date, seat_type}
    - train: 1 row, same as flight
    - attraction: (visit_dates × ticket_types) rows, each {product_id, price, quantity, date, ticket_type}

    Hard-reject on any missing product_id lookup (no fallback/fabrication).
    """
    hotels = environment.get("hotels") or {}
    flights = environment.get("flights") or {}
    trains = environment.get("trains") or {}
    attractions = environment.get("attractions") or {}
    env_time = environment.get("time", "2026-08-01 10:00:00")

    full_orders = []

    for idx, intent in enumerate(intents):
        otype = intent.get("type")
        action = intent.get("action", "create")
        status = intent.get("status", "paid")

        # Generate order_id
        order_id = f"{task_id}T{idx+1:03d}"

        # Handle cancel/modify/pay actions: reference an existing env.orders entry.
        # We resolve the real order from environment.orders and carry over its
        # store_id/products/total_price, changing only the status. These intents
        # reference an order_id, so a missing 'type' is tolerated (inferred from order).
        # cancel/pay reference an existing env.orders entry; we resolve the real
        # order and carry over its store_id/products/total_price, changing only
        # status. modify is intentionally NOT handled here: a "改签" is modeled as
        # a cancel(old)+create(new) pair (matching official OTA + delivery), so a
        # single modify intent that clones the old order would produce a task whose
        # "changed" order is identical to the original — contradicting its rubric.
        if action == "modify":
            raise OTABlueprintSynthesisError(
                f"Task {task_id} intent[{idx}] action=modify is not supported; "
                f"express 改签 as a cancel(old order_id)+create(new candidate) pair"
            )
        if action in ("cancel", "pay"):
            ref_order_id = intent.get("order_id")
            if not ref_order_id:
                raise OTABlueprintSynthesisError(
                    f"Task {task_id} intent[{idx}] action={action} missing order_id"
                )
            existing = (environment.get("orders") or {}).get(ref_order_id)
            if not existing:
                raise OTABlueprintSynthesisError(
                    f"Task {task_id} intent[{idx}] action={action} references "
                    f"order_id={ref_order_id} not found in environment.orders"
                )
            full_orders.append({
                "order_id": ref_order_id,
                "order_type": existing.get("order_type", otype),
                "user_id": user_id,
                "store_id": existing.get("store_id", ""),
                "note": existing.get("note", ""),
                "location": existing.get("location"),
                "dispatch_time": existing.get("dispatch_time", ""),
                "shipping_time": existing.get("shipping_time"),
                "delivery_time": existing.get("delivery_time", ""),
                "total_price": existing.get("total_price", 0),
                "create_time": existing.get("create_time", env_time),
                "update_time": env_time,
                "status": status,
                "products": existing.get("products", []),
            })
            continue

        # Create action requires a valid type
        if not otype:
            raise OTABlueprintSynthesisError(
                f"Task {task_id} intent[{idx}] missing 'type'"
            )

        # Create action: expand products
        store_id = intent.get(f"{otype}_id")
        if not store_id:
            raise OTABlueprintSynthesisError(
                f"Task {task_id} intent[{idx}] type={otype} missing {otype}_id"
            )

        details = intent.get("details", {})

        if otype == "hotel":
            entity = hotels.get(store_id)
            if not entity:
                raise OTABlueprintSynthesisError(
                    f"Task {task_id} intent[{idx}] hotel_id={store_id} not in environment"
                )
            products = _expand_hotel_products(entity, details, task_id, idx)
            # Official convention: order.location is null even for hotels (410/412
            # official hotel orders carry null; hotel address lives in env.hotels).
            location = None

        elif otype == "flight":
            entity = flights.get(store_id)
            if not entity:
                raise OTABlueprintSynthesisError(
                    f"Task {task_id} intent[{idx}] flight_id={store_id} not in environment"
                )
            products = _expand_flight_products(entity, details, task_id, idx)
            location = None

        elif otype == "train":
            entity = trains.get(store_id)
            if not entity:
                raise OTABlueprintSynthesisError(
                    f"Task {task_id} intent[{idx}] train_id={store_id} not in environment"
                )
            products = _expand_train_products(entity, details, task_id, idx)
            location = None

        elif otype == "attraction":
            entity = attractions.get(store_id)
            if not entity:
                raise OTABlueprintSynthesisError(
                    f"Task {task_id} intent[{idx}] attraction_id={store_id} not in environment"
                )
            products = _expand_attraction_products(entity, details, task_id, idx)
            location = None

        else:
            raise OTABlueprintSynthesisError(
                f"Task {task_id} intent[{idx}] unknown type={otype}"
            )

        # Calculate total_price
        total_price = sum(p["price"] * p["quantity"] for p in products)

        full_orders.append({
            "order_id": order_id,
            "order_type": otype,
            "user_id": user_id,
            "store_id": store_id,
            "note": "",
            "location": location,
            "dispatch_time": "",
            "shipping_time": None,
            "delivery_time": "",
            "total_price": total_price,
            "create_time": env_time,
            "update_time": env_time,
            "status": status,
            "products": products,
        })

    # NOTE(2026-06-08): 不再 mutate 交通票数。旧的 _align_transport_quantity_to_travelers
    # 会用"景点单日票数总和 / age_diff floor"猜 traveler 数再 bump 交通 quantity，但它只改
    # order、不改 rubric，于是制造 gold↔rubric 矛盾（实测污染 7/167 任务，含单人行程被灌成 2
    # 张）。改为信任 LLM 一次性自洽产出的 order+rubric；票数对不上的任务交给 feasibility
    # 的 transport_quantity 规则**筛掉**而非篡改。
    return full_orders


def _expand_hotel_products(
    hotel: dict[str, Any],
    details: dict[str, Any],
    task_id: str,
    intent_idx: int,
) -> list[dict[str, Any]]:
    """Expand hotel intent to products: (nights × room_types) rows."""
    check_in = details.get("check_in")
    check_out = details.get("check_out")
    room_types = details.get("room_types") or details.get("room_type")
    quantity = details.get("quantity", 1)

    if not check_in or not check_out:
        raise OTABlueprintSynthesisError(
            f"Task {task_id} intent[{intent_idx}] hotel missing check_in/check_out"
        )

    if isinstance(room_types, str):
        room_types = [room_types]
    elif not isinstance(room_types, list):
        raise OTABlueprintSynthesisError(
            f"Task {task_id} intent[{intent_idx}] hotel room_types must be string or list"
        )

    # Calculate nights
    try:
        ci = _date.fromisoformat(check_in)
        co = _date.fromisoformat(check_out)
    except ValueError as e:
        raise OTABlueprintSynthesisError(
            f"Task {task_id} intent[{intent_idx}] hotel invalid date format: {e}"
        ) from e

    nights = []
    cur = ci
    while cur < co:
        nights.append(cur.isoformat())
        cur += _timedelta(days=1)

    if not nights:
        raise OTABlueprintSynthesisError(
            f"Task {task_id} intent[{intent_idx}] hotel check_out <= check_in"
        )

    # Build products: nights × room_types
    products = []
    entity_products = hotel.get("products", [])

    for night in nights:
        for room_type in room_types:
            # Find matching product_id in entity.products
            matching = [
                p for p in entity_products
                if p.get("date") == night and p.get("room_type") == room_type
            ]
            if not matching:
                raise OTABlueprintSynthesisError(
                    f"Task {task_id} intent[{intent_idx}] hotel no product for "
                    f"date={night} room_type={room_type} in hotel {hotel['hotel_id']}"
                )
            product = matching[0]
            products.append({
                "product_id": product["product_id"],
                "price": product["price"],
                "quantity": quantity,
                "date": night,
                "room_type": room_type,
            })

    return products


def _expand_flight_products(
    flight: dict[str, Any],
    details: dict[str, Any],
    task_id: str,
    intent_idx: int,
) -> list[dict[str, Any]]:
    """Expand flight intent to products: 1 row."""
    departure_date = details.get("departure_date") or details.get("date")
    seat_type = details.get("seat_type")
    quantity = details.get("quantity", 1)

    if not departure_date or not seat_type:
        raise OTABlueprintSynthesisError(
            f"Task {task_id} intent[{intent_idx}] flight missing departure_date/seat_type"
        )

    entity_products = flight.get("products", [])
    matching = [
        p for p in entity_products
        if p.get("date") == departure_date and p.get("seat_type") == seat_type
    ]
    if not matching:
        raise OTABlueprintSynthesisError(
            f"Task {task_id} intent[{intent_idx}] flight no product for "
            f"date={departure_date} seat_type={seat_type} in flight {flight['flight_id']}"
        )

    product = matching[0]
    return [{
        "product_id": product["product_id"],
        "price": product["price"],
        "quantity": quantity,
        "date": departure_date,
        "seat_type": seat_type,
    }]


def _expand_train_products(
    train: dict[str, Any],
    details: dict[str, Any],
    task_id: str,
    intent_idx: int,
) -> list[dict[str, Any]]:
    """Expand train intent to products: 1 row."""
    departure_date = details.get("departure_date") or details.get("date")
    seat_type = details.get("seat_type")
    quantity = details.get("quantity", 1)

    if not departure_date or not seat_type:
        raise OTABlueprintSynthesisError(
            f"Task {task_id} intent[{intent_idx}] train missing departure_date/seat_type"
        )

    entity_products = train.get("products", [])
    matching = [
        p for p in entity_products
        if p.get("date") == departure_date and p.get("seat_type") == seat_type
    ]
    if not matching:
        raise OTABlueprintSynthesisError(
            f"Task {task_id} intent[{intent_idx}] train no product for "
            f"date={departure_date} seat_type={seat_type} in train {train['train_id']}"
        )

    product = matching[0]
    return [{
        "product_id": product["product_id"],
        "price": product["price"],
        "quantity": quantity,
        "date": departure_date,
        "seat_type": seat_type,
    }]


def _expand_attraction_products(
    attraction: dict[str, Any],
    details: dict[str, Any],
    task_id: str,
    intent_idx: int,
) -> list[dict[str, Any]]:
    """Expand attraction intent to products: (visit_dates × ticket_types) rows."""
    # `date` fallback kept in sync with _rectify_env_supply_for_orders so a rectified
    # cell is always findable here (avoids rectify-inject-then-expand-raise mismatch).
    visit_dates = details.get("visit_dates") or details.get("visit_date") or details.get("date")
    ticket_types = details.get("ticket_types") or details.get("ticket_type")
    # Per-ticket-type counts: prefer an explicit {票种: 张数} map so "一张成人票
    # 一张老年票" expands to 1+1, not quantity×each. A scalar quantity means
    # "this many of EACH ticket_type" only as a fallback when no map is given.
    ticket_quantities = details.get("ticket_quantities") or details.get("ticket_quantity")
    quantity = details.get("quantity", 1)

    if not visit_dates or not ticket_types:
        raise OTABlueprintSynthesisError(
            f"Task {task_id} intent[{intent_idx}] attraction missing visit_dates/ticket_types"
        )

    if isinstance(visit_dates, str):
        visit_dates = [visit_dates]
    if isinstance(ticket_types, str):
        ticket_types = [ticket_types]

    def _qty_for(ticket_type: str) -> int:
        if isinstance(ticket_quantities, dict):
            return int(ticket_quantities.get(ticket_type, 1))
        return int(quantity)

    products = []
    entity_products = attraction.get("products", [])

    for visit_date in visit_dates:
        for ticket_type in ticket_types:
            matching = [
                p for p in entity_products
                if p.get("date") == visit_date and p.get("ticket_type") == ticket_type
            ]
            if not matching:
                raise OTABlueprintSynthesisError(
                    f"Task {task_id} intent[{intent_idx}] attraction no product for "
                    f"date={visit_date} ticket_type={ticket_type} in attraction {attraction['attraction_id']}"
                )
            product = matching[0]
            products.append({
                "product_id": product["product_id"],
                "price": product["price"],
                "quantity": _qty_for(ticket_type),
                "date": visit_date,
                "ticket_type": ticket_type,
            })

    return products


# ===== Resolution validation =====

def _validate_required_orders_resolve(
    required_orders: list[Any],
    environment: dict[str, Any],
    task_id: str,
) -> None:
    """Hard-reject tasks where LLM intents reference non-existent entity ids.

    This validates the LLM output (intents) BEFORE expansion to full orders.
    Each intent must carry a `*_id` matching a record in environment, so that
    the expansion step can find the actual products. If the LLM hallucinates
    an id we have no choice but to skip — silent fixup would corrupt the eval signal.

    Note: This function still uses old schema (type + *_id) because it runs
    before _expand_to_full_orders converts intents to new schema.
    """
    pools = {
        "hotel": set((environment.get("hotels") or {}).keys()),
        "flight": set((environment.get("flights") or {}).keys()),
        "train": set((environment.get("trains") or {}).keys()),
        "attraction": set((environment.get("attractions") or {}).keys()),
    }
    if not isinstance(required_orders, list):
        raise OTABlueprintSynthesisError(
            f"Task {task_id} required_orders must be a list, got {type(required_orders).__name__}"
        )
    for idx, order in enumerate(required_orders):
        if not isinstance(order, dict):
            raise OTABlueprintSynthesisError(
                f"Task {task_id} required_orders[{idx}] is not a dict"
            )

        action = order.get("action", "create")
        # 改签 must be expressed as a cancel(old)+create(new) pair, not a single
        # modify intent (see _expand_to_full_orders). Reject modify up front with
        # a clear message so the LLM regenerates in the supported shape.
        if action == "modify":
            raise OTABlueprintSynthesisError(
                f"Task {task_id} required_orders[{idx}] action=modify unsupported; "
                f"express 改签 as cancel(old order_id)+create(new candidate)"
            )
        # cancel/pay reference an existing env.orders entry by order_id, not a
        # candidate entity. This must match the action grouping in
        # _expand_to_full_orders.
        if action in ("cancel", "pay"):
            if not order.get("order_id"):
                raise OTABlueprintSynthesisError(
                    f"Task {task_id} required_orders[{idx}] (action={action}) missing order_id; "
                    f"must reference an existing order in environment.orders"
                )
            continue

        otype = order.get("type")
        if otype not in pools:
            raise OTABlueprintSynthesisError(
                f"Task {task_id} required_orders[{idx}] has unknown type={otype!r}"
            )
        ref_id = order.get(f"{otype}_id") or order.get("details", {}).get(f"{otype}_id")
        if not ref_id:
            raise OTABlueprintSynthesisError(
                f"Task {task_id} required_orders[{idx}] (type={otype}) missing {otype}_id; "
                f"must reference a real candidate in environment.{otype}s"
            )
        if ref_id not in pools[otype]:
            raise OTABlueprintSynthesisError(
                f"Task {task_id} required_orders[{idx}] references unknown "
                f"{otype}_id={ref_id!r}; not found in environment.{otype}s "
                f"(available: {sorted(pools[otype])[:3]}…)"
            )


# ===== Supply rectifier =====
#
# Why this exists:
#   service_db samples target hotel room qty in [1,6], target seat qty in [8,30],
#   target ticket qty in [50,200]. The LLM-produced required_orders may demand
#   more rooms than the env actually carries (most common), or address a date
#   the env did not generate at all. Without this hook, ~28% of OTA synth tasks
#   are literally unsatisfiable in their own env.
#
# Strategy: deterministic post-processing AFTER required_orders resolve. For each
# (entity_id, date, key) cell referenced by a required_order, raise its quantity
# to >= demand; if the cell is missing, inject one using a price drawn from the
# entity's existing products of the same key.

_HotelKey = tuple[str, str]  # (room_type, date)
_TransKey = tuple[str, str]  # (seat_type, date)
_AttrKey = tuple[str, str]  # (ticket_type, date)


def _iter_nights(check_in: str, check_out: str) -> list[str]:
    ci = _date.fromisoformat(check_in)
    co = _date.fromisoformat(check_out)
    nights = []
    cur = ci
    while cur < co:
        nights.append(cur.isoformat())
        cur += _timedelta(days=1)
    return nights


def _median_price_for_key(products: list[dict[str, Any]], key_field: str, key_value: str) -> int:
    """Median price across same-key products; fall back to entity median, else 0."""
    same = [p["price"] for p in products if p.get(key_field) == key_value and "price" in p]
    if not same:
        same = [p["price"] for p in products if "price" in p]
    if not same:
        return 0
    same.sort()
    return int(same[len(same) // 2])


def _next_product_id(entity_id: str, products: list[dict[str, Any]]) -> str:
    used = set()
    max_idx = 0
    for p in products:
        pid = p.get("product_id", "")
        if pid.startswith(f"{entity_id}_P"):
            try:
                idx = int(pid.split("_P")[-1])
                used.add(idx)
                if idx > max_idx:
                    max_idx = idx
            except ValueError:
                continue
    nxt = max_idx + 1
    while nxt in used:
        nxt += 1
    return f"{entity_id}_P{nxt:05d}"


def _bump_or_inject(
    entity: dict[str, Any],
    entity_id: str,
    key_field: str,
    key_value: str,
    date_value: str,
    demand: int,
    extra_fields: dict[str, Any],
) -> None:
    """Ensure entity.products has at least one product matching (key, date) with quantity >= demand."""
    products = entity.setdefault("products", [])
    matches = [
        p for p in products
        if p.get(key_field) == key_value and p.get("date") == date_value
    ]
    if matches:
        # Bump the highest-quantity matching product up to demand.
        best = max(matches, key=lambda p: p.get("quantity", 0))
        if best.get("quantity", 0) < demand:
            best["quantity"] = demand
        return
    # No matching cell — inject one. Use price median across same key (or entity).
    new_product = {
        "product_id": _next_product_id(entity_id, products),
        "price": _median_price_for_key(products, key_field, key_value),
        "quantity": demand,
        "date": date_value,
        "product_type": entity.get(extra_fields.get("type_field", "hotel_type"), "target"),
        key_field: key_value,
    }
    products.append(new_product)


def _rectify_env_supply_for_orders(
    environment: dict[str, Any],
    required_orders: list[dict[str, Any]],
) -> None:
    """Mutate environment in place so every (cancel-action excluded) required_order
    has env supply >= its details.quantity. Cancel/modify orders only need the
    referenced order to exist in environment.orders; we leave them alone.
    """
    hotels = environment.get("hotels") or {}
    flights = environment.get("flights") or {}
    trains = environment.get("trains") or {}
    attractions = environment.get("attractions") or {}

    for order in required_orders:
        if order.get("action") in ("cancel", "modify", "pay"):
            continue
        otype = order.get("type")
        details = order.get("details") or {}
        qty = details.get("quantity")
        # Attractions may carry per-ticket-type quantities instead of a scalar;
        # don't skip them just because the scalar is absent.
        ticket_quantities = details.get("ticket_quantities") or details.get("ticket_quantity")
        has_ticket_qty = isinstance(ticket_quantities, dict) and ticket_quantities
        if (not isinstance(qty, int) or qty <= 0) and not has_ticket_qty:
            continue

        if otype == "hotel":
            hid = order.get("hotel_id") or details.get("hotel_id")
            entity = hotels.get(hid)
            if not entity:
                continue
            # Support both room_types (array) and room_type (single) — must match
            # _expand_hotel_products which expands (nights × room_types).
            room_types = details.get("room_types") or details.get("room_type")
            if isinstance(room_types, str):
                room_types = [room_types]
            ci, co = details.get("check_in"), details.get("check_out")
            if not (room_types and ci and co):
                continue
            try:
                nights = _iter_nights(ci, co)
            except ValueError:
                continue
            for night in nights:
                for room_type in room_types:
                    _bump_or_inject(
                        entity, hid, "room_type", room_type, night, qty,
                        extra_fields={"type_field": "hotel_type"},
                    )

        elif otype in ("flight", "train"):
            id_key = f"{otype}_id"
            pool = flights if otype == "flight" else trains
            eid = order.get(id_key) or details.get(id_key)
            entity = pool.get(eid)
            if not entity:
                continue
            seat_type = details.get("seat_type")
            dep_date = details.get("departure_date") or details.get("date")
            if not (seat_type and dep_date):
                continue
            _bump_or_inject(
                entity, eid, "seat_type", seat_type, dep_date, qty,
                extra_fields={"type_field": f"{otype}_type"},
            )

        elif otype == "attraction":
            aid = order.get("attraction_id") or details.get("attraction_id")
            entity = attractions.get(aid)
            if not entity:
                continue
            # Support both ticket_types/visit_dates (arrays) and singular forms —
            # must match _expand_attraction_products (visit_dates × ticket_types).
            ticket_types = details.get("ticket_types") or details.get("ticket_type")
            if isinstance(ticket_types, str):
                ticket_types = [ticket_types]
            visit_dates = details.get("visit_dates") or details.get("visit_date") or details.get("date")
            if isinstance(visit_dates, str):
                visit_dates = [visit_dates]
            if not (ticket_types and visit_dates):
                continue

            def _ticket_qty(tt: str) -> int:
                if has_ticket_qty:
                    return int(ticket_quantities.get(tt, 1))
                return int(qty)

            for visit_date in visit_dates:
                for ticket_type in ticket_types:
                    _bump_or_inject(
                        entity, aid, "ticket_type", ticket_type, visit_date, _ticket_qty(ticket_type),
                        extra_fields={"type_field": "attraction_type"},
                    )


# ===== Prompt construction =====

# Map: axis_name -> variant_name -> Chinese constraint line injected into system prompt.
_PHRASING_CONSTRAINT_LINES: dict[str, dict[str, str]] = {
    "itinerary_expression": {
        "explicit_sequence": "用户会显式给出预订顺序，例如\"先订去程，再根据去程日期订酒店，最后订返程\"。",
        "anchor_date_first": "用户先给出关键日期锚点，再用相对时间，例如\"论坛 5 月 5 日，我想前一天到\"。",
        "duration_constraint": (
            "用户给总行程天数，但 instruction **必须同时给出明确的出发日期和返程日期**"
            "（例如\"8 月 1 日出发，8 月 4 日返程，玩 4 天\"），不要留\"你帮我算返程\"这种"
            "开放推理——\"玩 N 天\"对返程日的算法有歧义（住 N-1 晚 vs 玩满 N 整天），"
            "teacher 与 gold 会算出不同结果。rubric 与 required_orders 的所有日期必须和"
            "instruction 显式写出的出发/返程日逐字一致。"
        ),
        "multi_leg_compare": "用户会要求比较多组日期/航线的总价，例如\"比较 1/22 出发和 1/23 出发哪个总价便宜\"。",
    },
    "hotel_quantity_expression": {
        "per_night_explicit": "用户每晚房间数显式说明，例如\"每晚订两间双床房\"。",
        "total_then_split": "用户给总间数再分晚数，例如\"一共 6 间，分三晚\"。",
        "duration_implicit": (
            "用户用日期范围表达入住，instruction **必须给出明确的入住日和退房日**"
            "（例如\"8 月 1 日入住，8 月 4 日退房\"），不要只说\"住一周\"让助手推断晚数；"
            "晚数 = 退房日 - 入住日，rubric 与 required_orders 的入住/退房日必须和 instruction 一致。"
        ),
        "fallback_room_type": "用户给出房型降级方案，例如\"三床房，没有就两间双床加一间大床\"。",
    },
    "traveler_composition_expression": {
        "explicit_ticket_types": "用户显式指定票型与张数，例如\"买两张成人票、一张儿童票\"。",
        "age_implicit": (
            "用户**只列关系与年龄**，让 agent 自己判断票型，例如\"我和爸妈（65岁）、孩子（8岁）\"。"
            "【反泄露】instruction **绝不能写出推断后的票型**：❌\"买1张成人票、1张老年票、1张儿童票\""
            "（票型已给=没留推断）；✅只给\"我、我妈65、我女儿8，你看票怎么买合适\"。"
            "票型/张数只许出现在 rubric / required_orders。"
        ),
        "role_implicit": (
            "用户**只给角色不给年龄**，让 agent 按角色推票型，例如\"四个大人、两个孩子\"。"
            "【反泄露】instruction 只给角色，❌不要写\"4张成人票2张儿童票\"，✅写\"我们四个大人带两个小孩\"，"
            "让 agent 把角色映射成票型；票型/张数只进 rubric / required_orders。"
        ),
        "avoid_stranger": (
            "用户要求不和陌生人拼、需按容量买足，例如\"6个初学者不想和陌生人拼课\"。"
            "【反泄露】instruction 只给人数 + 不拼诉求，❌不要写\"买8人套餐/包8人班\"，"
            "✅让 agent 自己按容量推该买多大的包；最终容量/份数只进 rubric / required_orders。"
        ),
    },
    "payment_intent_expression": {
        "direct_confirm": "用户直接表达下单+支付意图，例如\"帮我下单并支付\"。",
        "implicit_confirm": "用户用模糊授权，需要助手推断要支付，例如\"订好就行\"。",
        "cancel_explicit": "用户显式要求取消旧订单，例如\"把旧票取消掉\"。",
        "modify_implicit": "用户用新参数隐含改签意图，例如\"改成 7 月 12 号的\"（实际需取消重下）。",
    },
    "conditional_branch_expression": {
        "weather_gate": "用户设置天气条件分支，例如\"如果第二天下雨就不买票\"。",
        "multi_day_compare": "用户要求按天气在多日中择优，例如\"查哪天温度最高，那天去青海湖\"。",
        "festival_anchor": "用户用节日/假日锚定日期，例如\"回程必须在元宵节当天上午\"。",
        "backup_branch": "用户给晴/雨双方案，例如\"晴天去户外，雨天改博物馆\"。",
    },
    # 反泄露铁律（2026-06-08 修复）：这些轴要求 agent 在 eval 时真正"自己推/查/比/算"。
    # agent 只看得到 instructions（看不到 rubric / required_orders）。因此**推理结论绝不能
    # 出现在 instructions 里**——instructions 只给"条件/线索/原始事实"，把推理过程留给 agent；
    # rubric / required_orders 才写"判定后的最终态"供 evaluator 对账。两者必须解耦。
    # 实测：cross_constraint 38% / implicit_infer 24% / open_lookup 29% 的旧数据把结论写进了
    # instruction，使任务退化成非推理难度（泄露组 pass 0.75 vs 真推理组 0.59）。
    "reasoning_depth_expression": {
        "compare_select": (
            "【需推理：比较择优】环境里有多个可比较的同类候选（target+distractor）。\n"
            "  · instructions 只写**比较准则**，绝不点名最终实体、也不剧透其属性值："
            "✅\"选离市政府最近的那家全季\"、\"返程选耗时最短的那班高铁\"；"
            "❌\"选离市政府最近的全季（即 XX 酒店）\"、❌\"看来看去还是 XX 酒店顺眼\"（直接点名=没留比较）。\n"
            "  · rubric 才写可判定的最终结果（如\"酒店应为距 XX 最近的一家（即 YY）\"），instruction 不许出现 YY。"
        ),
        "cross_constraint": (
            "【需推理：跨产品依赖】一个选择触发另一个约束。\n"
            "  · instructions 必须保留**条件句原貌**，让 agent 自己判定触发与否，**不能替用户把链推完**："
            "✅\"如果返程定在下午3点后，酒店就得能延迟到下午2点退房\"（agent 要先查返程时间再决定）；"
            "❌\"返程是下午出发的，所以酒店必须能延迟到2点退房\"（已把条件判定成事实=泄露）、"
            "❌\"既然亚朵能延迟退房，那就订早上9点的高铁\"（用户自己把链解完了=泄露）。\n"
            "  · rubric 与 required_orders 写条件判定后的最终态，两条约束都可判定且自洽；但 instruction 只给\"如果…就…\"。"
        ),
        "implicit_infer": (
            "【需推理：隐式推断】用户只给**原始事实**，让 agent 自行推出规格。\n"
            "  · instructions 只给原始线索，**不许直接写出推断结果**："
            "✅\"我爸61我妈57，你看怎么买票合适\"（agent 推：1老年+1成人）、✅\"预算一般，住经济点就行\"；"
            "❌\"订两张成人票和一张老年票\"（票型已给=没留推断）、❌\"住低价带的经济酒店\"（已替 agent 落档）。\n"
            "  · rubric 写推理后的结果（如\"含1张老年票\"），不复述原话；instruction 只给年龄/预算等事实。"
        ),
        "open_lookup": (
            "【需推理：开放检索】用户给检索条件，不给名字，让 agent 查出来。\n"
            "  · instructions 只给**检索条件**，绝不报出目标名字、也不要\"是不是叫 XX\"式确认："
            "✅\"查查安阳有没有跟封神相关的历史遗址类景点\"；"
            "❌\"查查是不是叫海上明珠塔\"（报出名字=检索退化成确认）、❌\"订那个叫 XX 的景点\"。\n"
            "  · **交通铁律**：需 agent 检索/择优车次航班时，instruction **绝不能写出目标车次号/航班号**"
            "（❌\"订 G3582\"、❌\"坐 HU6656 那班\"），只给出发到达城市+日期+席别等条件，"
            "让 agent 自己在候选里查；车次号/航班号只许出现在 rubric / required_orders。\n"
            "  · rubric 写成检索条件 + 应得结果（如\"应查到并预订 XX\"），instruction 不许出现 XX。"
        ),
    },
}


# Pre-Round patch: skeleton-level hard constraints. v2 teacher eval found the LLM
# writing rubrics that contradict the skeleton (e.g. "所有订单未支付" on a
# fresh_all_paid task), causing correct agents to be judged ❌. These constraints
# bind rubric + required_orders semantics to the skeleton so they cannot diverge.
_SKELETON_CONSTRAINTS: dict[str, str] = {
    "fresh_all_paid": (
        "本任务 skeleton=fresh_all_paid（全新行程，全部支付）：\n"
        "  - 所有 required_orders.status 必须为 paid。\n"
        "  - rubric 不得出现\"未支付\"/\"先不付\"/\"取消\"/\"退款\"/\"改签\"语义。\n"
        "  - 无历史旧单可引用，rubric 不得提及取消/支付旧单。"
    ),
    "create_no_pay": (
        "本任务 skeleton=create_no_pay（创建但部分/全部不支付）：\n"
        "  - 至少 1 条 required_orders.status=unpaid。\n"
        "  - rubric 必须包含\"未支付\"/\"先不付\"/\"暂不支付\"语义，且与 unpaid 订单对应。\n"
        "  - 不得把所有订单都写成 paid。"
    ),
    "cancel_then_create": (
        "本任务 skeleton=cancel_then_create（取消旧单后重订）：\n"
        "  - required_orders 必须包含至少 1 条 action=cancel（status=cancelled），\n"
        "    其 order_id 引用 existing_orders 里的真实旧单。\n"
        "  - rubric 必须包含\"取消\"语义，并明确取消的是哪一类旧单。\n"
        "  - 取消后新建的订单按需 create + paid。"
    ),
    "modify_then_pay": (
        "本任务 skeleton=modify_then_pay（改签后补差价支付）：\n"
        "  - 改签必须表达为**两条配对**：一条 action=cancel 退掉旧交通单（status=cancelled，\n"
        "    order_id 引用 existing_orders），外加一条 action=create 的新交通单（引用候选池里\n"
        "    不同的车次/航班 id、不同日期或座位，status=paid）。\n"
        "  - **不要**用单条 action=modify（旧实现会照抄旧单日期价格，与「改签到新日期+补差价」\n"
        "    的 rubric 自相矛盾）。\n"
        "  - rubric 必须包含\"改签\"/\"退订原票\"/\"改订新票\"语义，并体现新票已支付/补了差价。\n"
        "  - 不得把任务写成纯新建无退订。"
    ),
}


def _build_system_prompt(phrasing_variant: dict[str, str], skeleton: str = "") -> str:
    """System prompt: role + output schema + skeleton + phrasing-mix constraints."""
    base = (
        "你是 VitaBench OTA 域的合成数据作者。给定任务蓝图（sub_type + 轴配置）"
        "和**真实候选池摘要**（hotels / flights / trains / attractions 各自的 id 列表与产品维度），\n"
        "你需要生成一条自然口语化的中文用户请求（instructions），并产出对应的评分标准（rubrics）"
        "与期望订单意图（required_orders）。订单意图必须**引用候选池里真实存在的 id**。\n"
        "\n严格要求：\n"
        "1) 只输出一个 JSON 对象，包含字段：instructions, rubrics, required_orders。\n"
        "2) instructions 是用户口语化中文请求，不写工具名、不写元字段、不出现 task_id 或候选 id。\n"
        "   - **叙事风格**：用第二人称「你」写一段完整的出行诉求（对标官方约 220-280 字），\n"
        "     先用 1-2 句交代**场景动机**（出差/婚礼/带娃/探亲/奖励自己等，可呼应 user_historical\n"
        "     _behaviors 与 profile），再把各项约束**用情境理由自然带出**，而非罗列参数。\n"
        "   - 例：不要写「去程经济舱2张，到达不晚于18点」，而写「因为落地后还要赶去参加晚宴，\n"
        "     去程别太晚到，订经济舱就行，我和我爱人两个人」。让预算/座位/品牌/房型/票种等约束\n"
        "     都有「为什么」的铺垫，读起来像真人完整说出的一段话。\n"
        "   - 信息要完整可判定（日期/人数/数量仍需明确），但语气自然、有起承，不是清单式短句堆叠。\n"
        "   - **反泄露铁律（最重要）**：agent 在 eval 时只看得到 instructions，看不到 rubric / "
        "required_orders。凡是\"需要 agent 比较/检索/条件判定/隐式推断\"才能得到的结论，"
        "instructions 里**只能给条件、线索、原始事实，绝不能写出结论本身**：\n"
        "     · 比较择优 → 给准则不给名字：✅\"选离市政府最近的全季\"，❌\"选离市政府最近的全季（即XX酒店）\"/\"还是XX顺眼\"；\n"
        "     · 跨约束依赖 → 保留\"如果…就…\"条件句，❌不要替用户判定成\"返程是下午的所以酒店要延迟退房\"；\n"
        "     · 隐式推断 → 给年龄/预算等事实，❌不要直接写\"买1张老年票\"/\"住经济档\"；\n"
        "     · 开放检索 → 给检索条件，❌不要报出目标名字或\"是不是叫XX\"式确认。\n"
        "     一句话：instruction 给\"题面\"，不给\"答案\"；答案只许出现在 rubric / required_orders。\n"
        "3) rubrics 是字符串数组，每条是可独立判定的中文评分点；条数对齐 rubric_count。\n"
        "   - rubric 应**按属性/约束**描述目标（如「酒店选用户最常住的全季品牌」「下单五星级\n"
        "     且提供早餐的酒店」「选距离市中心最近的那家」），让 agent 凭约束推出唯一答案；\n"
        "   - **不要**直接钉死候选实体名（如「酒店选择网鱼电竞酒店」），那样不给推理空间且\n"
        "     易与 distractor 混淆。日期/房型/票数/状态这类可写具体值。\n"
        "4) required_orders 是订单意图的简化表示（代码会自动展开为完整订单格式），元素形如：\n"
        "   {\"type\": \"hotel|flight|train|attraction\", \"action\": \"create|cancel|modify\","
        " \"status\": \"paid|unpaid|cancelled\", \"<type>_id\": \"<候选池里的真实 id>\", "
        "\"details\": {...}}。\n"
        "   - hotel.details 含 check_in, check_out, room_types (数组或单值), quantity；\n"
        "   - flight/train.details 含 departure_date, seat_type, quantity；\n"
        "   - attraction.details 含 visit_dates (数组或单值), ticket_types (数组或单值)，以及\n"
        "     **ticket_quantities**（dict，如 {\"成人票\":1,\"老年票\":1}，按票种给张数）。\n"
        "     「一张成人票一张老年票」必须写成 ticket_quantities={\"成人票\":1,\"老年票\":1}（各1张），\n"
        "     **不要**用标量 quantity（标量会被理解为每个票种各 N 张，导致总票数翻倍，与 rubric 矛盾）。\n"
        "     rubric 写「总数量」时必须 = ticket_quantities 各票种之和。\n"
        "5) <type>_id **必须**来自候选摘要里相应的字段；不要编造。\n"
        "6) 所有日期一律 YYYY-MM-DD。交通票数（flight/train 的 quantity）规则：\n"
        "   - 去程与返程**票数必须相等**（同一行人往返同乘），且 = 本次出行需要座位的人数；\n"
        "   - 这个票数必须与 instruction 描述的同行人、以及每条交通 rubric 写的张数**逐字一致**\n"
        "     （rubric 写「2张」则 order quantity 必须=2，不要一个写 2 一个写 3）；\n"
        "   - 景点票可含儿童/老人票，景点票总数**可以**与交通票数不同（如带未占座小孩：交通 2 张、\n"
        "     景点 2 成人+1 儿童=3 张），不要为对齐景点票而擅自改交通票数。\n"
        "   - 同一晚酒店 quantity 按所需间数，与 rubric 一致。\n"
        "7) 不输出 markdown、不输出注释、不输出多余字段。\n"
        "\n已有订单处理：\n"
        "7.5) 当候选摘要包含 existing_orders 时，这些是用户已有的历史订单。\n"
        "   - action=cancel：required_orders 中对应旧单用 {\"type\": ..., \"action\": \"cancel\","
        " \"order_id\": \"<existing_orders 里的 order_id>\", \"status\": \"cancelled\"}。\n"
        "   - **改签**（换车次/航班/日期/座位）：不要用单条 action=modify，而是输出**两条**配对：\n"
        "     ① {\"action\": \"cancel\", \"order_id\": \"<旧单 order_id>\", \"status\": \"cancelled\"}（退掉旧票），\n"
        "     ② {\"type\": <同类型>, \"action\": \"create\", \"<type>_id\": \"<候选池里的新车次/航班 id>\","
        " \"status\": \"paid\", \"details\": {新日期/座位/数量}}（订新票并支付差价）。\n"
        "     新单必须引用与旧单**不同**的候选 id、不同日期或座位，体现真实改签，不能照抄旧单。\n"
        "   - 仍需 create 的新单：正常填 <type>_id + action=\"create\"。\n"
        "   - unpaid 旧单需补支付时：用 {\"action\": \"pay\", \"order_id\": \"...\", \"status\": \"paid\"}。\n"
        "   - rubric 必须明确引用旧单操作（如'取消订单 XX'、'支付未付订单 XX'、'原车次退订并改签到新车次 YY'）。\n"
        "   - 不引用旧单的 fresh 场景无需关注此规则。\n"
        "7.6) existing_orders 里的 is_trip_related 字段标记旧单与本次行程的关系：\n"
        "   - is_trip_related=true：该旧单和本次行程相关。用户可能在 instruction 里说\n"
        "     \"和上次一样订 XX\"、\"上次去 XX 玩，这次还住那里\"等引用表达。\n"
        "     rubric 应该明确提到引用关系（如\"复用上次订单 OTA_O00003 的酒店\"）。\n"
        "   - is_trip_related=false：该旧单是无关背景订单，不应在 instruction/rubric 里提及。\n"
        "\n行程闭环（hard）：\n"
        "8) 当 blueprint.transport_type ∈ {train, flight, mixed} 时，required_orders 必须\n"
        "   同时包含『去程』和『返程』两条 transport order：\n"
        "   - 去程：departure_date = 行程首日，departure_city = 出发城市\n"
        "   - 返程：departure_date = 行程末日，departure_city = 目的城市\n"
        "   - 两条 order 的 departure_date 必须不同。\n"
        "9) 所有 hotel.check_in / check_out 必须落在 [去程, 返程] 区间内：check_in ≥ 去程 date，\n"
        "   check_out ≤ 返程 date。\n"
        "10) 所有 attraction.visit_dates 必须落在 [去程, 返程] 区间内（含端点）。\n"
        "11) 当 blueprint.transport_type == none 时，**不要**生成任何 flight / train order。\n"
        "12) required_orders 里只能引用 type==target 的候选；distractor 候选用于训练分辨能力，\n"
        "    不应出现在期望状态里。\n"
        "\n数量约束（订单复杂度，贴合官方分布 hard）：\n"
        "12.1) 官方任务平均仅 ~3.4 条 required_orders，**不要**把候选池里的实体都订满。\n"
        "12.2) 酒店：默认整段行程只订 **1 家**酒店连住（hotel_config=single_*），按 (入住夜数 ×\n"
        "      房型数) 展开多行属正常，但实体数=1。仅当 hotel_config=multi_multi/tour 时才允许\n"
        "      订 2 家（如分城市/分段），且最多 2 家。\n"
        "12.3) 景点：以 **0~1 个**为主。除非 instruction 的行程明确需要多日多景点，否则不要为了\n"
        "      凑数每天安排一个景点；最多 2 个，且每个景点应与用户画像/行程动机吻合。\n"
        "12.4) blueprint.transport_type == none 的任务可以是纯酒店或纯景点，不必酒店+景点+交通\n"
        "      全配齐；按 instruction 真实需求决定包含哪几类，宁缺毋滥。\n"
        "\n条件分支一致性（含 weather/闭馆/节假日分支时 hard）：\n"
        "12.5) 当 instruction 含天气/闭馆/节假日等条件分支时，candidate 摘要里的 weather 字段和\n"
        "      景点 opening_hours 是**已确定的事实**。rubric 与 required_orders 必须描述**分支\n"
        "      判定后的最终结果**，不得钉死分支触发前的原始计划。\n"
        "12.6) 例：若某景点在计划日闭馆/下雨，rubric 应写「改到 X 日游玩」或「不预订该景点」等\n"
        "      最终态，required_orders 的日期/有无也要与之一致；**不要**同时出现「原定 8/3 游玩」\n"
        "      和实际「8/5 预订」这种自相矛盾的 rubric（会导致正确执行的 agent 被判 0）。\n"
        "\n事实一致性（rubric ↔ required_orders ↔ instruction，hardest）：\n"
        "12.7) required_orders 是**唯一权威事实**。每条 rubric 里出现的日期 / 座位舱位 / 房型 /\n"
        "      票型与票数 / 间数 / 订单支付状态，**必须逐字等于**对应 required_order 的真实值。\n"
        "      严禁 rubric 写一个值、required_orders 写另一个值（最常见踩雷：返程/退房日期、\n"
        "      一等座 vs 二等座、家庭房 vs 大床房、paid vs unpaid）。\n"
        "12.8) **日期口径唯一**：返程日 = 行程末日；酒店退房日 = 最后一晚日期 + 1；住 N 晚 ⇒\n"
        "      check_out - check_in = N。instruction 写出的任何日期/天数表述，必须能用这套口径\n"
        "      推回到与 required_orders 完全一致的日期，不允许留「玩 N 天自己算」式开放歧义。\n"
        "12.9) **逐订单支付映射**：instruction 里「X 先不付 / Y 订好就行」这类分项支付意图，必须\n"
        "      和 required_orders 的 status 一一对应——被点名「先不付」的那一类/那一单 status=\n"
        "      unpaid，其余 paid；rubric 的每条支付断言也要指明是**哪一单**并与该单 status 一致，\n"
        "      不得写笼统的「所有订单未支付」与逐单状态打架。\n"
        "\n推理深度（向官方任务的耦合约束看齐 hard）：\n"
        "12.10) 官方任务约半数含**比较择优 / 跨约束依赖 / 隐式推理 / 开放检索**，而非并列直给。\n"
        "       在 reasoning_depth phrasing 命中时，instruction 应自然包含这类推理点，但务必保证：\n"
        "   a) **比较择优**：环境里要有可比较的多个候选（如距离不同的酒店、耗时不同的车次），\n"
        "      rubric 写成判定后的唯一结果（如「酒店应为距 XX 最近者，即 YY」），且 required_orders\n"
        "      选中的正是该结果；\n"
        "   b) **跨约束依赖**：「若 A 则 B」两条约束都要可判定，且 required_orders 反映 A 实际取值下\n"
        "      的 B（不要让 rubric 停留在条件式，要落到最终态）；\n"
        "   c) **隐式推理**：rubric 写推理后的结论（如老年票/低价带），不复述用户原话；\n"
        "   d) 推理点不得制造自相矛盾——所有 rubric 仍须与 required_orders、environment 事实一致\n"
        "      （服从 12.7 唯一权威事实）。\n"
        "\n用户画像利用（让 instruction 写出真实需求）：\n"
        "13) payload 含 profile（10 字段：职业/性别/年龄段/常住地/家庭住址/工作地址/饮食禁忌/\n"
        "    家庭情况/性格）和 user_historical_behaviors（7 个基础身份字段 + 5 个旅行历史字段）。\n"
        "    请据此写出贴合\n"
        "    人物的请求，例如：\n"
        "    - 按 user_historical_behaviors.已支付品牌情况 的高频品牌写「还是订我常住的全季」；\n"
        "    - 按 常消费酒店价格带 让预算落在该区间（如「预算控制在 500-1000」）；\n"
        "    - 按 家庭情况=有娃 写亲子需求（家庭房/儿童票/主题乐园），按 有老人 写适老需求；\n"
        "    - 按 性格 调整语气（急躁→催促直接；容易焦虑→反复确认细节）；\n"
        "    - 按 已支付交通情况 的高频交通方式选去返程（常坐高铁的用户优先 train）。\n"
        "14) 画像只用于让 instruction/rubric 更真实，**不要**把 profile 字段名或元信息原样写进\n"
        "    instruction（用户不会说\"我的性格字段是…\"）。rubric 可引用画像推导出的偏好\n"
        "    （如\"酒店品牌应为用户常住的全季\"）。\n"
    )

    # Skeleton-level hard constraints (Pre-Round patch): keep rubric/order
    # semantics from contradicting the task skeleton.
    skel_line = _SKELETON_CONSTRAINTS.get(skeleton)
    if skel_line:
        base = base + "\n=== skeleton 硬约束（不可违反）===\n" + skel_line + "\n"

    if not phrasing_variant:
        return base

    lines = ["", "=== 表达约束 (phrasing_mix) ==="]
    for axis_name, variant_name in phrasing_variant.items():
        line = _PHRASING_CONSTRAINT_LINES.get(axis_name, {}).get(variant_name)
        if line:
            lines.append(f"- [{axis_name}={variant_name}] {line}")
    return base + "\n".join(lines) + "\n"


def _build_user_payload(
    blueprint: dict[str, Any],
    blueprint_data: dict[str, Any],
    phrasing_variant: dict[str, str],
    candidate_summary: dict[str, Any],
    environment: dict[str, Any],
) -> dict[str, Any]:
    profile = blueprint.get("profile") or {}
    # Full official 10-field profile (Round 2). The LLM uses these to write a
    # realistic request (brand preference, family scene, dietary notes, etc.).
    payload: dict[str, Any] = {
        "task_id": blueprint["task_id"],
        "category": blueprint["category"],
        "sub_type": blueprint["sub_type"],
        "profile": {
            "用户id": profile.get("用户id"),
            "职业": profile.get("职业"),
            "性别": profile.get("性别"),
            "年龄段": profile.get("年龄段"),
            "常住地": profile.get("常住地"),
            "家庭住址": profile.get("家庭住址"),
            "工作地址": profile.get("工作地址"),
            "饮食禁忌": profile.get("饮食禁忌"),
            "家庭情况": profile.get("家庭情况"),
            "性格": profile.get("性格"),
        },
        # user_historical_behaviors is what the OTA agent actually sees at eval
        # time; surfacing it here lets the LLM ground references like "按你常住
        # 的全季品牌订" / "和上次一样走高铁".
        "user_historical_behaviors": environment.get("user_historical_behaviors", {}),
        "blueprint": {
            "transport_type": blueprint_data["transport_type"],
            "hotel_config": blueprint_data["hotel_config"],
            "rubric_count": blueprint_data["rubric_count"],
            "age_diff": blueprint_data["age_diff"],
        },
        "phrasing_variant": phrasing_variant,
        "candidates": candidate_summary,
    }

    for k in ("force_branch", "ini_orders_count", "cancel_pattern",
              "unpaid_product", "modify_target"):
        if k in blueprint_data:
            payload["blueprint"][k] = blueprint_data[k]

    return payload


# ===== Validation / scenario projection =====

def _scenario_profile(profile: dict[str, Any]) -> dict[str, Any]:
    """Project the enriched profile into vita's user_scenario.user_profile shape.

    Outputs the official 10 Chinese-key fields (Round 2). Falls back gracefully
    if a field is missing so the projection never raises.
    """
    return {
        "用户id": profile.get("用户id") or "",
        "职业": profile.get("职业") or "",
        "性别": profile.get("性别") or "",
        "年龄段": profile.get("年龄段") or "",
        "常住地": profile.get("常住地") or "",
        "家庭住址": profile.get("家庭住址") or "",
        "工作地址": profile.get("工作地址") or "",
        "饮食禁忌": profile.get("饮食禁忌") or "",
        "家庭情况": profile.get("家庭情况") or "",
        "性格": profile.get("性格") or "",
    }


# ===== Multi-state expected_states (per-order partition) =====
#
# Official OTA tasks partition `expected_states` ~1:1 with required_orders: each
# order gets its own state whose `state_rubrics` are the rubrics describing that
# order, while every state still carries the full required_orders set (verified:
# n_states == n_orders for 84/100 official tasks, n_orders+1 for 14, +2 for 2 —
# the extra state(s) hold cross-order constraints like total price / weather
# branch). We reproduce that by grouping orders into semantic units (same
# entity + same primary date), assigning each rubric to the order-group whose
# anchors it matches best, and emitting any unassigned cross-order rubrics as a
# trailing "overall" state. State count is capped at the official max of 8.

_OTA_STATE_CAP = 8

# Order-type display words used as a coarse anchor when entity-name/date hints
# are absent from a rubric.
_ORDER_TYPE_WORDS: dict[str, tuple[str, ...]] = {
    "hotel": ("酒店", "民宿", "客栈", "宾馆", "住宿", "房", "入住", "退房"),
    "flight": ("航班", "机票", "飞机", "航空"),
    "train": ("火车", "高铁", "动车", "车次", "列车"),
    "attraction": ("景点", "景区", "门票", "参观", "游玩"),
}

# Cross-order rubric markers: if a rubric only matches these (no per-order
# anchor) it belongs in the trailing overall state, not any single order.
_CROSS_ORDER_WORDS: tuple[str, ...] = (
    "所有订单", "总价", "总额", "预算", "不超过", "行程", "天气", "下雨", "晴",
    "温度", "连贯", "覆盖", "全部", "整个", "拼房", "拼座", "人数", "出行需求",
)


def _entity_display_name(order: dict[str, Any], environment: dict[str, Any]) -> str:
    """Best-effort human name of the order's entity (flight no. / hotel name)."""
    otype = order.get("order_type")
    pool_key = {
        "hotel": "hotels", "flight": "flights",
        "train": "trains", "attraction": "attractions",
    }.get(otype)
    if not pool_key:
        return ""
    entity = (environment.get(pool_key) or {}).get(order.get("store_id")) or {}
    for field in ("hotel_name", "flight_number", "train_number", "attraction_name"):
        if entity.get(field):
            return str(entity[field])
    return ""


def _order_anchors(order: dict[str, Any], environment: dict[str, Any]) -> dict[str, Any]:
    """Anchor tokens that identify a single order inside a rubric string."""
    dates = sorted({p.get("date") for p in order.get("products", []) if p.get("date")})
    return {
        "type": order.get("order_type"),
        "name": _entity_display_name(order, environment),
        "dates": dates,
        "type_words": _ORDER_TYPE_WORDS.get(order.get("order_type"), ()),
    }


def _rubric_order_score(rubric: str, anchors: dict[str, Any]) -> int:
    """How strongly a rubric points at one order-group. Higher = more specific."""
    score = 0
    name = anchors.get("name") or ""
    if name and name in rubric:
        score += 5  # exact entity name is the strongest signal
    for d in anchors.get("dates", []):
        # match both ISO (2026-08-01) and spoken (8月1日) date forms
        if d and d in rubric:
            score += 2
        mo_da = _spoken_date(d)
        if mo_da and mo_da in rubric:
            score += 2
    if any(w in rubric for w in anchors.get("type_words", ())):
        score += 1
    return score


def _spoken_date(iso: str | None) -> str:
    """2026-08-01 -> 8月1日 (the form rubrics usually use)."""
    if not iso:
        return ""
    try:
        d = _date.fromisoformat(iso)
    except ValueError:
        return ""
    return f"{d.month}月{d.day}日"


def _order_group_key(order: dict[str, Any]) -> tuple[str, str, str]:
    """Group orders into semantic units: same entity + same primary date collapse
    into one state (mirrors official tasks that bundle multi-row attraction/hotel
    orders for one venue+day under a single state)."""
    dates = sorted({p.get("date") for p in order.get("products", []) if p.get("date")})
    primary_date = dates[0] if dates else ""
    return (order.get("order_type") or "", order.get("store_id") or "", primary_date)


# Markers that assert an order IS paid (not "暂不支付"/"先不付"). Used to decide
# whether paid gold orders are actually covered by a payment-status rubric.
_PAID_ASSERT_MARKERS = ("已支付", "需支付", "支付成功", "已付", "状态为已支付", "支付状态为已支付")
# Markers that mean an order is intentionally NOT paid — must NOT count as
# covering a paid order (this was the bug: a "暂不支付" rubric short-circuited
# the guard and left paid orders unchecked on mixed-payment tasks).
_UNPAID_MARKERS = ("未支付", "先不付", "暂不支付", "不支付", "暂不付")

# Reasoning axes that require the agent to FIND the target itself; on these the
# instruction must not name the answer 车次/航班号. Non-reasoning tasks (user
# explicitly dictates the train/flight) may legitimately carry the number.
_TRANSPORT_REASONING_AXES = ("compare_select", "open_lookup", "implicit_infer", "cross_constraint")

# traveler_composition axes where the agent must INFER ticket types from
# ages/roles; the instruction must not spell out the resolved 票型. The
# explicit_ticket_types axis legitimately names them (user dictated), so it is
# excluded even when paired with an implicit reasoning_depth.
_TICKET_INFER_TRAVELER_AXES = ("age_implicit", "role_implicit", "avoid_stranger")
_TICKET_TYPE_WORDS = ("成人票", "老年票", "儿童票", "学生票", "婴儿票")


def _assert_no_target_transport_leak(
    instructions: str,
    required_orders: list[dict[str, Any]],
    environment: dict[str, Any],
    reasoning_depth: str | None,
    task_id: str,
) -> None:
    """Bug1 guard: reject reasoning tasks that name the NEW train/flight number.

    Reasoning tasks must make the agent pick the right train/flight from the
    candidate pool using the trip clues; if the instruction spells out the exact
    target 车次/航班号 the task degenerates into copy-the-answer. Only applies to
    reasoning axes — a non-reasoning task where the user explicitly dictates the
    車次 may legitimately carry the number. Old (already owned / cancelled)
    orders also carry their numbers legitimately, so we only check NEWLY created
    orders (synth order_id prefix `OTA_`; old orders use the `S...` store-id
    form). Each new transport order's store_id resolves to a candidate carrying
    the real number.
    """
    if reasoning_depth not in _TRANSPORT_REASONING_AXES:
        return
    if not instructions or not required_orders:
        return
    trains = environment.get("trains") or {}
    flights = environment.get("flights") or {}
    leaked: list[str] = []
    for order in required_orders:
        order_id = str(order.get("order_id") or "")
        if not order_id.startswith("OTA_"):
            continue  # old/owned order — its number may appear legitimately
        if str(order.get("status")) == "cancelled":
            continue
        store_id = order.get("store_id")
        otype = order.get("order_type")
        number = None
        if otype == "train":
            number = (trains.get(store_id) or {}).get("train_number")
        elif otype == "flight":
            number = (flights.get(store_id) or {}).get("flight_number")
        if number and number in instructions:
            leaked.append(str(number))
    if leaked:
        raise OTABlueprintSynthesisError(
            f"Task {task_id} instruction leaks target transport number(s) "
            f"{sorted(set(leaked))}; reasoning task must not name the answer 车次/航班."
        )


def _assert_no_ticket_type_leak(
    instructions: str,
    traveler_axis: str | None,
    task_id: str,
) -> None:
    """Bug1 guard (ticket types): reject ticket-inference tasks naming the 票型.

    On age_implicit / role_implicit / avoid_stranger the agent must infer the
    ticket breakdown from ages/roles; if the instruction already says
    "买1张成人票、1张老年票" the task degenerates into copy-the-answer. The
    explicit_ticket_types axis legitimately names the types (user dictated them),
    so it is excluded even when paired with an implicit reasoning_depth.
    """
    if traveler_axis not in _TICKET_INFER_TRAVELER_AXES:
        return
    if not instructions:
        return
    leaked = [w for w in _TICKET_TYPE_WORDS if w in instructions]
    if leaked:
        raise OTABlueprintSynthesisError(
            f"Task {task_id} instruction leaks resolved ticket type(s) "
            f"{leaked} on inference axis '{traveler_axis}'; must give only "
            f"ages/roles and let the agent infer 票型."
        )


def _ensure_payment_rubric(
    required_orders: list[dict[str, Any]],
    rubrics: list[str],
    task_id: str,
) -> list[str]:
    """Bug3 fix: guarantee a payment-status rubric when gold has paid orders.

    Some LLM-written rubric sets check every trip attribute but never assert
    payment, so an agent could create-but-not-pay and still score reward==1.
    When gold contains paid order(s) and no rubric ASSERTS paid status, we inject
    one deterministic assertion.

    The check keys on paid-assertion markers specifically, NOT any payment word:
    on mixed-payment tasks (a few paid + one unpaid) the LLM often writes only an
    "景点订单暂不支付" rubric, which mentions 支付 but covers the UNPAID order, not
    the paid ones. Counting that as coverage (the earlier bug) left paid orders
    unchecked. A rubric counts as paid-coverage only if it carries a paid-assert
    marker and is not dominated by an unpaid marker.
    """
    has_paid = any(str(o.get("status")) == "paid" for o in required_orders)
    if not has_paid:
        return rubrics

    def _asserts_paid(rubric: str) -> bool:
        r = str(rubric)
        if not any(m in r for m in _PAID_ASSERT_MARKERS):
            return False
        # "暂不支付/先不付" rubrics are about the unpaid order; they don't cover paid ones.
        if any(m in r for m in _UNPAID_MARKERS) and "已支付" not in r and "支付状态为已支付" not in r:
            return False
        return True

    if any(_asserts_paid(r) for r in rubrics):
        return rubrics
    return rubrics + ["所有需支付的订单状态均应为已支付（paid），不得遗留未支付订单。"]


def _build_expected_states(
    required_orders: list[dict[str, Any]],
    rubrics: list[str],
    environment: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build the official OTA multi-state shape via per-order rubric grouping.

    Every state carries the full required_orders set (official invariant); only
    `state_rubrics` are partitioned. Each semantic order-group becomes one state
    whose rubrics are those matching its entity/date/type anchors; rubrics that
    match no single order (total price, weather branch, "所有订单…") collapse into
    a trailing overall state. State count is capped at 8 (official max). Falls
    back to a single state when grouping yields < 2 populated states.
    """
    if not required_orders or not rubrics:
        return [{"required_orders": required_orders, "optional_orders": [], "state_rubrics": rubrics}]

    env = environment or {}

    # 1. Collapse orders into semantic groups, preserving first-seen order.
    group_keys: list[tuple[str, str, str]] = []
    group_anchors: dict[tuple[str, str, str], dict[str, Any]] = {}
    for order in required_orders:
        key = _order_group_key(order)
        if key not in group_anchors:
            group_keys.append(key)
            group_anchors[key] = _order_anchors(order, env)

    # 2. Assign each rubric to its best-matching order-group, or to overall.
    buckets: dict[tuple[str, str, str], list[str]] = {k: [] for k in group_keys}
    overall: list[str] = []
    for rubric in rubrics:
        best_key, best_score = None, 0
        for key in group_keys:
            s = _rubric_order_score(rubric, group_anchors[key])
            if s > best_score:
                best_key, best_score = key, s
        # A pure cross-order rubric (no per-order anchor) goes to overall even if
        # it incidentally matched a type word.
        is_cross = any(w in rubric for w in _CROSS_ORDER_WORDS)
        if best_key is not None and best_score >= (2 if is_cross else 1):
            buckets[best_key].append(rubric)
        else:
            overall.append(rubric)

    # 3. Emit one state per non-empty order-group (in order), then the overall
    #    state if it carries cross-order rubrics.
    states: list[dict[str, Any]] = []
    for key in group_keys:
        if buckets[key]:
            states.append({
                "required_orders": required_orders,
                "optional_orders": [],
                "state_rubrics": buckets[key],
            })
    if overall:
        states.append({
            "required_orders": required_orders,
            "optional_orders": [],
            "state_rubrics": overall,
        })

    # 4. Fallback: not enough spread → single state with all rubrics.
    if len(states) < 2:
        return [{"required_orders": required_orders, "optional_orders": [], "state_rubrics": rubrics}]

    # 5. Cap at the official max of 8 states: fold the tail into the last state.
    if len(states) > _OTA_STATE_CAP:
        head = states[: _OTA_STATE_CAP - 1]
        tail_rubrics: list[str] = []
        for s in states[_OTA_STATE_CAP - 1:]:
            tail_rubrics.extend(s["state_rubrics"])
        head.append({
            "required_orders": required_orders,
            "optional_orders": [],
            "state_rubrics": tail_rubrics,
        })
        states = head

    return states



def _validate_ota_task(task: dict[str, Any]) -> None:
    required_fields = [
        "id", "domain", "environment", "user_scenario", "instructions",
        "evaluation_criteria", "message_history",
    ]
    for field in required_fields:
        if field not in task:
            raise OTABlueprintSynthesisError(f"Task missing required field: {field}")

    if not task["instructions"] or not isinstance(task["instructions"], str):
        raise OTABlueprintSynthesisError(
            f"Task {task['id']} instructions must be a non-empty string"
        )
    if not isinstance(task["environment"], dict):
        raise OTABlueprintSynthesisError(
            f"Task {task['id']} environment must be a dict"
        )
    ec = task.get("evaluation_criteria") or {}
    expected_states = ec.get("expected_states")
    overall_rubrics = ec.get("overall_rubrics")
    if not isinstance(expected_states, list) or not expected_states:
        raise OTABlueprintSynthesisError(
            f"Task {task['id']} evaluation_criteria.expected_states must be a non-empty list"
        )
    if not isinstance(overall_rubrics, list) or not overall_rubrics:
        raise OTABlueprintSynthesisError(
            f"Task {task['id']} evaluation_criteria.overall_rubrics must be a non-empty list"
        )
