from __future__ import annotations

from typing import Any


def validate_tasks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    issues: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks):
        prefix = task.get("id") or f"task[{idx}]"
        _require(task, "id", prefix, issues)
        _require(task, "domain", prefix, issues)
        env = _require(task, "environment", prefix, issues)
        _require(task, "user_scenario", prefix, issues)
        _require(task, "instructions", prefix, issues)
        criteria = _require(task, "evaluation_criteria", prefix, issues)
        domain = task.get("domain")
        if isinstance(env, dict):
            if domain == "ota":
                _validate_ota_environment(prefix, env, issues)
            elif domain == "instore":
                _validate_instore_environment(prefix, env, issues)
            elif domain == "delivery,ota,instore":
                _validate_cross_environment(prefix, task, env, issues)
            else:
                for key in ["time", "user_id", "weather", "location", "user_historical_behaviors", "stores"]:
                    _require(env, key, f"{prefix}.environment", issues)
                _validate_locations(prefix, env.get("location"), issues)
                _validate_stores(prefix, env.get("stores"), issues)
        if isinstance(criteria, dict):
            _validate_criteria(prefix, criteria, env if isinstance(env, dict) else {}, issues)
            if task.get("domain") == "ota" and isinstance(env, dict):
                _validate_ota_task_semantics(prefix, task, env, criteria, issues)
    return {
        "ok": not issues,
        "task_count": len(tasks),
        "issue_count": len(issues),
        "issues": issues,
    }


def _require(
    obj: dict[str, Any],
    key: str,
    prefix: str,
    issues: list[dict[str, Any]],
) -> Any:
    value = obj.get(key)
    if value in (None, "", [], {}):
        issues.append({"path": f"{prefix}.{key}", "message": "required field is empty"})
    return value


def _validate_locations(prefix: str, locations: Any, issues: list[dict[str, Any]]) -> None:
    if not isinstance(locations, list) or not locations:
        issues.append({"path": f"{prefix}.environment.location", "message": "location must be a non-empty list"})
        return
    for idx, loc in enumerate(locations):
        if not isinstance(loc, dict):
            continue
        lon = loc.get("longitude")
        lat = loc.get("latitude")
        if not _is_valid_lon_lat(lon, lat):
            issues.append({"path": f"{prefix}.environment.location[{idx}]", "message": "invalid longitude/latitude"})


def _validate_stores(prefix: str, stores: Any, issues: list[dict[str, Any]]) -> None:
    if not isinstance(stores, dict) or not stores:
        issues.append({"path": f"{prefix}.environment.stores", "message": "stores must be a non-empty dict"})
        return
    target_like = 0
    for store_id, store in stores.items():
        if store.get("store_id") != store_id:
            issues.append({"path": f"{prefix}.environment.stores.{store_id}", "message": "store_id key mismatch"})
        loc = store.get("location") or {}
        if not _is_valid_lon_lat(loc.get("longitude"), loc.get("latitude")):
            issues.append({"path": f"{prefix}.environment.stores.{store_id}.location", "message": "invalid store location"})
        products = store.get("products") or []
        if not products:
            issues.append({"path": f"{prefix}.environment.stores.{store_id}.products", "message": "store has no products"})
        for product in products:
            tags = set(product.get("tags") or [])
            if {"清淡", "不辣", "易消化", "分量足", "适合多人", "热食", "少油", "新鲜"} & tags:
                target_like += 1
            if product.get("price", 0) <= 0:
                issues.append({"path": f"{prefix}.environment.stores.{store_id}.products", "message": "product price must be positive"})
    if target_like == 0:
        issues.append({"path": f"{prefix}.environment.stores", "message": "no product has tags that support a plausible delivery target"})


def _validate_criteria(prefix: str, criteria: dict[str, Any], env: dict[str, Any], issues: list[dict[str, Any]]) -> None:
    states = criteria.get("expected_states")
    rubrics = criteria.get("overall_rubrics")
    if not isinstance(states, list) or not states:
        issues.append({"path": f"{prefix}.evaluation_criteria.expected_states", "message": "expected_states must be non-empty"})
    if not isinstance(rubrics, list) or len(rubrics) < 3:
        issues.append({"path": f"{prefix}.evaluation_criteria.overall_rubrics", "message": "rubrics should contain at least 3 items"})
    if isinstance(states, list):
        for idx, state in enumerate(states):
            orders = state.get("required_orders") if isinstance(state, dict) else None
            if not isinstance(orders, list) or not orders:
                issues.append({"path": f"{prefix}.evaluation_criteria.expected_states[{idx}]", "message": "required_orders must be non-empty"})
                continue
            _validate_required_objects(prefix, idx, orders, env, issues)


def _validate_required_objects(
    prefix: str,
    state_idx: int,
    orders: list[dict[str, Any]],
    env: dict[str, Any],
    issues: list[dict[str, Any]],
) -> None:
    initial_orders = env.get("orders") or {}
    initial_books = env.get("books") or {}
    initial_reservations = env.get("reservations") or {}
    for order_idx, order in enumerate(orders):
        path = f"{prefix}.evaluation_criteria.expected_states[{state_idx}].required_orders[{order_idx}]"
        if "order_id" in order:
            if order.get("status") == "cancelled" and order.get("order_id") not in initial_orders:
                issues.append({"path": path, "message": "cancelled order should reference an initial environment order"})
            loc = order.get("location")
            if loc is not None and not _is_valid_lon_lat(loc.get("longitude"), loc.get("latitude")):
                issues.append({"path": f"{path}.location", "message": "invalid order location"})
            products = order.get("products") or []
            if order.get("status") != "cancelled" and not products:
                issues.append({"path": f"{path}.products", "message": "non-cancelled order must contain products"})
        elif "book_id" in order:
            if order.get("status") == "cancelled" and order.get("book_id") not in initial_books:
                issues.append({"path": path, "message": "cancelled book should reference an initial environment book"})
            if order.get("customer_count", 0) <= 0:
                issues.append({"path": path, "message": "book customer_count must be positive"})
        elif "reservation_id" in order:
            if order.get("status") == "cancelled" and order.get("reservation_id") not in initial_reservations:
                issues.append({"path": path, "message": "cancelled reservation should reference an initial environment reservation"})
            if order.get("customer_count", 0) <= 0:
                issues.append({"path": path, "message": "reservation customer_count must be positive"})
        else:
            issues.append({"path": path, "message": "required object must be order, book, or reservation"})


def _validate_cross_environment(
    prefix: str,
    task: dict[str, Any],
    env: dict[str, Any],
    issues: list[dict[str, Any]],
) -> None:
    for key in ["time", "user_id", "weather", "location", "user_historical_behaviors"]:
        _require(env, key, f"{prefix}.environment", issues)
    _validate_locations(prefix, env.get("location"), issues)

    component_domains = _cross_component_domains(task, env)
    if "delivery" in component_domains:
        _require(env, "stores", f"{prefix}.environment", issues)
        _validate_stores(prefix, env.get("stores"), issues)
    if "ota" in component_domains:
        _validate_ota_environment(prefix, env, issues)
    if "instore" in component_domains:
        _validate_instore_environment(prefix, env, issues)


def _cross_component_domains(task: dict[str, Any], env: dict[str, Any]) -> set[str]:
    metadata = task.get("_synth_metadata") or {}
    domains = metadata.get("component_domains") if isinstance(metadata, dict) else None
    if isinstance(domains, list):
        return {str(domain) for domain in domains if domain in {"delivery", "ota", "instore"}}

    inferred: set[str] = set()
    if env.get("stores"):
        inferred.add("delivery")
    if env.get("shops"):
        inferred.add("instore")
    if env.get("hotels") or env.get("attractions") or env.get("flights") or env.get("trains"):
        inferred.add("ota")
    return inferred or {"delivery", "ota", "instore"}


def _validate_ota_task_semantics(
    prefix: str,
    task: dict[str, Any],
    env: dict[str, Any],
    criteria: dict[str, Any],
    issues: list[dict[str, Any]],
) -> None:
    instructions = str(task.get("instructions") or "")
    if "飞机加火车" in instructions and "去程飞机" not in instructions and "返程" not in instructions:
        issues.append({
            "path": f"{prefix}.instructions",
            "message": "ambiguous mixed transport wording; use explicit wording such as 去程飞机、返程高铁/火车",
        })
    room_preference = _extract_after_marker(
        instructions,
        "房型偏好",
        ["，", "。", "；", ",", ";"],
    )
    seat_preference = _extract_after_marker(
        instructions,
        "席别/舱位按",
        ["来", "，", "。", "；", ",", ";"],
    )
    states = criteria.get("expected_states") or []
    if not isinstance(states, list):
        return
    has_transport_expected = any(
        isinstance(order, dict)
        and order.get("status") != "cancelled"
        and order.get("order_type") in {"flight", "train"}
        for state in states
        if isinstance(state, dict)
        for order in (state.get("required_orders") or [])
    )
    if has_transport_expected and not any(marker in instructions for marker in ["经济舱", "商务舱", "二等座", "一等座", "商务座"]):
        issues.append({
            "path": f"{prefix}.instructions",
            "message": "transport expected state requires a seat/cabin preference, but instructions do not mention one",
        })
    stores_by_type = {
        "flight": env.get("flights") or {},
        "train": env.get("trains") or {},
    }
    for state_idx, state in enumerate(states):
        if not isinstance(state, dict):
            continue
        by_key: dict[tuple[str, str, str], set[str]] = {}
        cancelled_transport_keys: set[tuple[str, str, str, str, str]] = set()
        active_transport_keys: set[tuple[str, str, str, str, str]] = set()
        for order_idx, order in enumerate(state.get("required_orders") or []):
            if not isinstance(order, dict):
                continue
            order_type = order.get("order_type")
            product = (order.get("products") or [{}])[0]
            product_path = f"{prefix}.evaluation_criteria.expected_states[{state_idx}].required_orders[{order_idx}].products[0]"
            if order_type in {"flight", "train"}:
                transport_key = (
                    str(order_type),
                    str(order.get("store_id") or ""),
                    str(product.get("product_id") or ""),
                    str(product.get("date") or ""),
                    str(product.get("seat_type") or ""),
                )
                if order.get("status") == "cancelled":
                    cancelled_transport_keys.add(transport_key)
                else:
                    active_transport_keys.add(transport_key)
            if order.get("status") == "cancelled":
                continue
            catalog_product = _find_ota_catalog_product(env, order, product)
            if catalog_product is None:
                issues.append({
                    "path": product_path,
                    "message": "expected product_id does not exist in the referenced OTA candidate catalog",
                })
            else:
                expected_qty = _safe_int(product.get("quantity"), default=0)
                inventory_qty = _safe_int(catalog_product.get("quantity"), default=0)
                if expected_qty > inventory_qty:
                    issues.append({
                        "path": product_path,
                        "message": f"expected quantity {expected_qty} exceeds catalog inventory {inventory_qty}",
                    })
            if order_type == "hotel" and room_preference:
                room_type = str(product.get("room_type") or "")
                if room_type and room_type != room_preference:
                    issues.append({
                        "path": product_path,
                        "message": f"hotel target room_type {room_type!r} does not match instruction room preference {room_preference!r}",
                    })
            if order_type in {"flight", "train"} and seat_preference:
                seat_type = str(product.get("seat_type") or "")
                if seat_type and seat_type != seat_preference:
                    issues.append({
                        "path": product_path,
                        "message": f"{order_type} target seat_type {seat_type!r} does not match instruction seat preference {seat_preference!r}",
                    })
                if order_type == "flight" and seat_preference.endswith("座"):
                    issues.append({
                        "path": f"{prefix}.instructions",
                        "message": "flight instruction uses train seat wording; use 经济舱 or 商务舱",
                    })
            if order_type == "attraction":
                ticket_type = str(product.get("ticket_type") or "")
                if ticket_type == "学生票" and not any(marker in instructions for marker in ["学生", "孩子", "表妹"]):
                    issues.append({
                        "path": product_path,
                        "message": "student ticket expected without student/child context in instructions",
                    })
                if ticket_type == "老人票" and not any(marker in instructions for marker in ["老人", "长辈", "父母", "奶奶"]):
                    issues.append({
                        "path": product_path,
                        "message": "senior ticket expected without senior context in instructions",
                    })
            if order_type not in {"flight", "train"}:
                continue
            store = stores_by_type[order_type].get(order.get("store_id"), {})
            key = (
                str(product.get("date") or ""),
                str(store.get("departure_city") or ""),
                str(store.get("arrival_city") or ""),
            )
            by_key.setdefault(key, set()).add(order_type)
        for (date, departure, arrival), types in by_key.items():
            if {"flight", "train"} <= types and date and departure and arrival:
                issues.append({
                    "path": f"{prefix}.evaluation_criteria.expected_states[{state_idx}]",
                    "message": (
                        "ambiguous mixed transport expected state; same date and direction require both flight and train. "
                        "Use go-flight/return-train, or make passenger split explicit and adjust rubrics."
                    ),
                })
        if cancelled_transport_keys & active_transport_keys:
            issues.append({
                "path": f"{prefix}.evaluation_criteria.expected_states[{state_idx}]",
                "message": "cancelled old transport order is identical to the newly required transport order",
            })


def _extract_after_marker(text: str, marker: str, terminators: list[str]) -> str:
    if marker not in text:
        return ""
    value = text.split(marker, 1)[1]
    end = len(value)
    for terminator in terminators:
        idx = value.find(terminator)
        if idx >= 0:
            end = min(end, idx)
    return value[:end].strip()


def _find_ota_catalog_product(env: dict[str, Any], order: dict[str, Any], product: dict[str, Any]) -> dict[str, Any] | None:
    container_name = {
        "hotel": "hotels",
        "attraction": "attractions",
        "flight": "flights",
        "train": "trains",
    }.get(str(order.get("order_type") or ""))
    if not container_name:
        return None
    store = (env.get(container_name) or {}).get(order.get("store_id")) or {}
    for candidate in store.get("products") or []:
        if isinstance(candidate, dict) and candidate.get("product_id") == product.get("product_id"):
            return candidate
    return None


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _validate_ota_environment(prefix: str, env: dict[str, Any], issues: list[dict[str, Any]]) -> None:
    for key in ["time", "user_id", "weather", "user_historical_behaviors", "hotels", "attractions", "flights", "trains"]:
        _require(env, key, f"{prefix}.environment", issues)
    if "orders" not in env:
        issues.append({"path": f"{prefix}.environment.orders", "message": "orders field is required, but may be empty"})
    locations = env.get("location")
    if isinstance(locations, list) and locations:
        _validate_locations(prefix, locations, issues)
    for container, id_key in [
        ("hotels", "hotel_id"),
        ("attractions", "attraction_id"),
        ("flights", "flight_id"),
        ("trains", "train_id"),
    ]:
        values = env.get(container)
        if not isinstance(values, dict) or not values:
            issues.append({"path": f"{prefix}.environment.{container}", "message": f"{container} must be a non-empty dict"})
            continue
        target_like = 0
        for object_id, obj in values.items():
            if not isinstance(obj, dict):
                continue
            if obj.get(id_key) != object_id:
                issues.append({"path": f"{prefix}.environment.{container}.{object_id}", "message": f"{id_key} key mismatch"})
            products = obj.get("products") or []
            if not products:
                issues.append({"path": f"{prefix}.environment.{container}.{object_id}.products", "message": "object has no products"})
            if obj.get(container[:-1] + "_type") == "target" or any(p.get("product_type") == "target" for p in products if isinstance(p, dict)):
                target_like += 1
        if target_like == 0:
            issues.append({"path": f"{prefix}.environment.{container}", "message": "no target-like candidate exists"})


def _validate_instore_environment(prefix: str, env: dict[str, Any], issues: list[dict[str, Any]]) -> None:
    for key in ["time", "user_id", "weather", "location", "user_historical_behaviors", "shops"]:
        _require(env, key, f"{prefix}.environment", issues)
    if "orders" not in env:
        issues.append({"path": f"{prefix}.environment.orders", "message": "orders field is required, but may be empty"})
    for key in ["books", "reservations"]:
        if key not in env:
            issues.append({"path": f"{prefix}.environment.{key}", "message": f"{key} field is required, but may be empty"})
    _validate_locations(prefix, env.get("location"), issues)
    shops = env.get("shops")
    if not isinstance(shops, dict) or not shops:
        issues.append({"path": f"{prefix}.environment.shops", "message": "shops must be a non-empty dict"})
        return
    target_like = 0
    for shop_id, shop in shops.items():
        if shop.get("shop_id") != shop_id:
            issues.append({"path": f"{prefix}.environment.shops.{shop_id}", "message": "shop_id key mismatch"})
        loc = shop.get("location") or {}
        if not _is_valid_lon_lat(loc.get("longitude"), loc.get("latitude")):
            issues.append({"path": f"{prefix}.environment.shops.{shop_id}.location", "message": "invalid shop location"})
        if shop.get("category") not in {"到餐", "到综"}:
            issues.append({"path": f"{prefix}.environment.shops.{shop_id}.category", "message": "shop category should be 到餐 or 到综"})
        products = shop.get("products") or []
        if not products:
            issues.append({"path": f"{prefix}.environment.shops.{shop_id}.products", "message": "shop has no products"})
        if shop.get("shop_type") == "target" or any(p.get("product_type") == "target" for p in products if isinstance(p, dict)):
            target_like += 1
        for product in products:
            if product.get("price", 0) <= 0:
                issues.append({"path": f"{prefix}.environment.shops.{shop_id}.products", "message": "product price must be positive"})
    if target_like == 0:
        issues.append({"path": f"{prefix}.environment.shops", "message": "no target-like shop/product exists"})


def _is_valid_lon_lat(lon: Any, lat: Any) -> bool:
    try:
        lon_f = float(lon)
        lat_f = float(lat)
    except (TypeError, ValueError):
        return False
    return 70 <= lon_f <= 140 and 3 <= lat_f <= 55


# ====== World-grounding (Layer-1 anchoring safety net) ======
#
# After generation, verify that every task's stores and order locations come
# from a real Gaode-anchored world rather than a fabricated one. Catches the
# historical failure modes recorded in REFACTOR_PLAN:
#
#   - `fallback` store ids (e.g. `FALLBACK_STORE`, `ADDR_*_fallback`)
#   - fabricated street names (`合成路11号`, `示例路`)
#   - the hardcoded Shanghai default coordinate `121.4737,31.2304` leaking into
#     a non-Shanghai task
#   - store/order coordinates that drift implausibly far from the task's own
#     real address anchors (a proxy for "this coordinate was invented")
#
# Tasks that violate grounding are dropped by the orchestrator and counted in
# the manifest, never silently shipped.

from vitabench_synth.core.feasibility_runtime import haversine_m as _haversine_m_int  # noqa: E402

FALLBACK_ID_MARKERS = ("fallback", "FALLBACK")
FABRICATED_ADDRESS_MARKERS = ("合成路", "示例路", "默认地址", "fallback")
SHANGHAI_DEFAULT_COORDS = [(121.4737, 31.2304), (121.50, 31.23)]
MAX_STORE_RADIUS_M = 60_000
CHINA_LON = (70.0, 140.0)
CHINA_LAT = (3.0, 55.0)


def check_task_grounding(task: dict[str, Any]) -> tuple[bool, list[dict[str, str]]]:
    """Return (grounded, issues) for a single task."""
    issues: list[dict[str, str]] = []
    env = task.get("environment") or {}
    stores = env.get("stores") or {}
    anchors = _anchor_coords(env)

    for store_id, store in stores.items():
        _check_id(store_id, "store_id", issues)
        _check_id(store.get("store_id"), "store.store_id", issues)
        loc = store.get("location") or {}
        _check_address(loc.get("address"), f"stores.{store_id}.address", issues)
        _check_coords(
            loc.get("longitude"),
            loc.get("latitude"),
            anchors,
            f"stores.{store_id}.location",
            issues,
        )
        for product in store.get("products") or []:
            _check_id(product.get("product_id"), "product.product_id", issues)

    for order in _all_order_locations(task):
        order_id, loc = order
        _check_address(loc.get("address"), f"order[{order_id}].address", issues)
        _check_coords(
            loc.get("longitude"),
            loc.get("latitude"),
            anchors,
            f"order[{order_id}].location",
            issues,
        )

    return (not issues, issues)


def filter_grounded_tasks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Split tasks into grounded (kept) and fabricated (dropped) sets."""
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for task in tasks:
        ok, issues = check_task_grounding(task)
        if ok:
            kept.append(task)
        else:
            dropped.append({"task_id": task.get("id"), "issues": issues})
    return {
        "total": len(tasks),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "pass_rate": round(len(kept) / max(1, len(tasks)), 4),
        "kept": kept,
        "dropped": dropped,
    }


def _anchor_coords(env: dict[str, Any]) -> list[tuple[float, float]]:
    anchors: list[tuple[float, float]] = []
    for loc in env.get("location") or []:
        if not isinstance(loc, dict):
            continue
        lon, lat = _as_float(loc.get("longitude")), _as_float(loc.get("latitude"))
        if lon is not None and lat is not None:
            anchors.append((lon, lat))
    return anchors


def _all_order_locations(task: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    out: list[tuple[str, dict[str, Any]]] = []
    env = task.get("environment") or {}
    for order_id, order in (env.get("orders") or {}).items():
        loc = order.get("location")
        if isinstance(loc, dict):
            out.append((str(order_id), loc))
    criteria = task.get("evaluation_criteria") or {}
    for state in criteria.get("expected_states") or []:
        for order in state.get("required_orders") or []:
            loc = order.get("location")
            if isinstance(loc, dict):
                out.append((str(order.get("order_id") or "?"), loc))
    return out


def _check_id(value: Any, path: str, issues: list[dict[str, str]]) -> None:
    if isinstance(value, str) and any(marker in value for marker in FALLBACK_ID_MARKERS):
        issues.append({"path": path, "message": f"fabricated fallback id: {value!r}"})


def _check_address(value: Any, path: str, issues: list[dict[str, str]]) -> None:
    if isinstance(value, str) and any(marker in value for marker in FABRICATED_ADDRESS_MARKERS):
        issues.append({"path": path, "message": f"fabricated address marker: {value!r}"})


def _check_coords(
    lon: Any,
    lat: Any,
    anchors: list[tuple[float, float]],
    path: str,
    issues: list[dict[str, str]],
) -> None:
    lon_f, lat_f = _as_float(lon), _as_float(lat)
    if lon_f is None or lat_f is None:
        issues.append({"path": path, "message": "missing or non-numeric coordinate"})
        return
    if not (CHINA_LON[0] <= lon_f <= CHINA_LON[1] and CHINA_LAT[0] <= lat_f <= CHINA_LAT[1]):
        issues.append({"path": path, "message": f"coordinate outside China bbox: {lon_f},{lat_f}"})
        return
    for dlon, dlat in SHANGHAI_DEFAULT_COORDS:
        if abs(lon_f - dlon) < 1e-4 and abs(lat_f - dlat) < 1e-4:
            issues.append({"path": path, "message": f"hardcoded Shanghai default coordinate: {lon_f},{lat_f}"})
            return
    if anchors:
        nearest = min(_haversine_m_int(lat_f, lon_f, a_lat, a_lon) for a_lon, a_lat in anchors)
        if nearest > MAX_STORE_RADIUS_M:
            issues.append({
                "path": path,
                "message": f"coordinate {int(nearest)}m from nearest anchor (>{MAX_STORE_RADIUS_M}m)",
            })


def _as_float(value: Any) -> float | None:
    try:
        if value in (None, "", []):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None
