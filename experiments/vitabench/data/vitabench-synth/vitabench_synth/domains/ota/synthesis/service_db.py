"""OTA service-DB synthesizer.

Builds the *environment* dict that lives under vita Task.environment and is
passed verbatim to OTADB.model_validate. Each call returns a self-contained
pool the agent can search through tools at eval time:

    {
      "time", "user_id", "orders",
      "weather":[Weather], "location":[Location],
      "hotels":{id: Hotel}, "flights":{id: Flight},
      "trains":{id: Train}, "attractions":{id: Attraction},
      "user_historical_behaviors":{...},
    }

Reference benchmark uses a hybrid pattern: real POIs (hotels / attractions /
airports / stations) are grounded via Gaode geocode + search_around to give
the agent a believable city anchor and address; product matrices (room types,
flight numbers, seat classes, ticket types, prices, dates) stay template-
generated because reference itself does this — flight number "MU2156" repeats
across 16 of the 100 official tasks, signalling a synthetic product layer.

This module implements that hybrid:
- City selection comes from the LLM-side blueprint (we don't force a fixed
  whitelist; we ground whatever city the LLM names).
- For each task we Gaode-anchor: home address, destination city center,
  destination airport / station, 4 hotels in destination city, 3-4 attractions
  in destination city. Cross-city distractors are pulled from a different
  search to keep schemas identical.
- Flight numbers / seat classes / room types / prices follow the same
  template logic reference uses.

If Gaode is unreachable or returns no POIs, we hard-reject (raise
ServiceDBSynthError) instead of fabricating coordinates: this matches OTA's
overall hard-reject contract documented in domains/ota/__init__.py.
"""

from __future__ import annotations

import random
from datetime import date as _date, datetime, timedelta
from typing import Any

from ....core.http_clients import GaodeClient
from ..quality.history import build_ota_history
from .distraction import (
    attraction_distraction_reason,
    hotel_distraction_reason,
    transport_distraction_reason,
)


class ServiceDBSynthError(Exception):
    """Raised when POI grounding fails for a city / keyword."""


_HOTEL_BRANDS = [
    ("全季酒店", 4, ["wifi", "商务中心", "停车场", "健身房"]),
    ("亚朵酒店", 4, ["wifi", "图书馆", "免费早餐", "停车场"]),
    ("如家精选", 3, ["wifi", "停车场", "24小时前台"]),
    ("汉庭酒店", 3, ["wifi", "24小时前台", "前台寄存"]),
    ("万豪酒店", 5, ["wifi", "游泳池", "健身房", "餐厅", "spa"]),
    ("希尔顿酒店", 5, ["wifi", "游泳池", "健身房", "餐厅", "酒吧"]),
    ("锦江之星", 3, ["wifi", "停车场", "免费早餐"]),
    ("维也纳酒店", 4, ["wifi", "餐厅", "停车场", "会议室"]),
]

_HOTEL_ROOM_PRESETS = [
    ("豪华大床房", 680),
    ("舒适双床房", 620),
    ("商务大床房", 580),
    ("亲子家庭房", 880),
    ("行政套房", 1280),
    ("标准三床房", 720),
]

_FLIGHT_AIRLINES = [
    ("MU", "中国东方航空"),
    ("CA", "中国国际航空"),
    ("CZ", "中国南方航空"),
    ("HU", "海南航空"),
    ("3U", "四川航空"),
]

_TRAIN_PREFIXES = ["G", "D", "Z", "T", "K"]
# High-speed (高铁/动车) vs slower conventional classes. Target trains draw from
# HSR so「坐高铁」is satisfiable; distractors may be slower (车型不符 distractor).
_TRAIN_PREFIXES_HSR = ["G", "D"]
_TRAIN_PREFIXES_SLOW = ["Z", "T", "K"]
_FLIGHT_SEAT_TYPES = [("经济舱", 1.0), ("商务舱", 2.6), ("头等舱", 4.5)]
_TRAIN_SEAT_TYPES = [("二等座", 1.0), ("一等座", 1.6), ("商务座", 3.0)]

_WEATHER_SUMMER = ["晴天", "多云", "阴天", "小雨", "阵雨", "雷阵雨"]
_WEATHER_WINTER = ["晴天", "多云", "阴天", "小雨", "雪天"]
_WEATHER_SPRING_AUTUMN = ["晴天", "多云", "阴天", "小雨", "阵雨"]


# ===== Public API =====

def build_ota_service_db(
    blueprint: dict[str, Any],
    rng: random.Random,
    gaode: GaodeClient,
    *,
    base_date: _date | None = None,
    home_city_override: str | None = None,
    destination_city_override: str | None = None,
) -> dict[str, Any]:
    """Construct the full vita-compatible environment for an OTA task.

    Hard-rejects on Gaode failure; never falls back to fabricated POIs.
    """
    if not gaode.enabled:
        raise ServiceDBSynthError(
            "Gaode API is disabled (no key configured); refusing to fabricate "
            "an OTA POI world. Configure GAODE_* keys in .env."
        )

    profile = blueprint.get("profile") or {}
    bp = blueprint["blueprint_data"]
    transport_type = bp.get("transport_type", "none")

    # Profile uses official Chinese-key schema (常住地/用户id) after Round 2;
    # fall back to legacy English keys for backward compatibility.
    home_city = (
        home_city_override
        or profile.get("常住地")
        or profile.get("home_city")
        or "北京"
    )
    destination_city = destination_city_override or _pick_destination(rng, home_city)
    if home_city == destination_city:
        raise ServiceDBSynthError(
            f"home_city == destination_city == {home_city!r}; pick a different "
            "destination upstream or set destination_city_override."
        )

    base_date = base_date or _date(2026, 8, 1)
    trip_nights = _trip_nights_from_blueprint(bp, rng)
    trip_dates = [base_date + timedelta(days=i) for i in range(trip_nights + 1)]
    outbound_date = trip_dates[0]
    return_date = trip_dates[-1]

    # Prefer the profile's user id; keep legacy English-key fallback so older
    # callers do not split user_scenario.user_profile and environment.user_id.
    user_id = profile.get("用户id") or profile.get("user_id") or _gen_user_id(rng)
    seed_id = _gen_seed_id(rng)

    # ----- Anchor home + destination via Gaode geocode (hard-reject on miss) -----
    home_address = profile.get("家庭住址", "")
    home_anchor = _geocode_precise_home(gaode, home_city, home_address) if home_address else _geocode_city_center(gaode, home_city)
    dest_anchor = _geocode_city_center(gaode, destination_city)

    # ----- Pools (real POIs + template products) -----
    hotels = _build_hotels(
        city=destination_city, dates=trip_dates[:-1], rng=rng,
        gaode=gaode, dest_anchor=dest_anchor, seed_id=seed_id,
    )

    flights: dict[str, Any] = {}
    trains: dict[str, Any] = {}
    if transport_type in ("flight", "mixed"):
        flights = _build_transport_pair(
            kind="flight", dep_city=home_city, arr_city=destination_city,
            outbound_date=outbound_date, return_date=return_date,
            rng=rng, gaode=gaode, seed_id=seed_id,
        )
    if transport_type in ("train", "mixed"):
        trains = _build_transport_pair(
            kind="train", dep_city=home_city, arr_city=destination_city,
            outbound_date=outbound_date, return_date=return_date,
            rng=rng, gaode=gaode, seed_id=seed_id,
        )

    attractions = _build_attractions(
        city=destination_city, dates=trip_dates[:-1], rng=rng,
        gaode=gaode, dest_anchor=dest_anchor, seed_id=seed_id,
    )

    # ----- Persist Gaode cache once per task to bound disk writes. -----
    gaode._save_cache()  # type: ignore[attr-defined]

    weather = _build_weather([home_city, destination_city], trip_dates, rng)
    location = _build_location(home_anchor, dest_anchor, dest_city=destination_city)
    uhb = build_ota_history(profile, home_city, rng)

    orders = _build_initial_orders(
        bp=bp, user_id=user_id, seed_id=seed_id,
        hotels=hotels, flights=flights, trains=trains, attractions=attractions,
        trip_dates=trip_dates, rng=rng,
    )

    return {
        "time": datetime.combine(
            base_date - timedelta(days=rng.randint(7, 30)),
            datetime.min.time().replace(hour=rng.randint(9, 18), minute=rng.randint(0, 59)),
        ).strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": user_id,
        "orders": orders,
        "weather": weather,
        "location": location,
        "hotels": hotels,
        "attractions": attractions,
        "flights": flights,
        "trains": trains,
        "user_historical_behaviors": uhb,
    }


# ===== Helpers — trip params =====

def _trip_nights_from_blueprint(bp: dict[str, Any], rng: random.Random) -> int:
    """Heuristic mapping rubric_count/hotel_config -> trip length in nights."""
    rubric_count = int(bp.get("rubric_count", 10))
    hotel_config = bp.get("hotel_config", "single_single")
    if hotel_config in ("multi_single", "multi_multi"):
        base = 3 + (rubric_count // 6)
    elif hotel_config == "tour":
        base = 4 + (rubric_count // 5)
    else:
        base = 1 + (rubric_count // 8)
    return max(1, min(7, base + rng.randint(-1, 1)))


# Cities that come up often in real travel; the LLM may pick others, in which
# case we still ground them via Gaode. This list is only used when neither the
# blueprint nor the call site supplies a destination.
_FALLBACK_CITIES = [
    "北京", "上海", "广州", "深圳", "成都", "杭州", "西安", "南京",
    "厦门", "青岛", "大连", "三亚", "丽江", "拉萨", "重庆", "武汉",
]


def _pick_destination(rng: random.Random, home: str) -> str:
    options = [c for c in _FALLBACK_CITIES if c != home]
    return rng.choice(options)


def _gen_seed_id(rng: random.Random) -> str:
    return f"S{rng.randint(10**16, 10**17 - 1)}"


def _gen_user_id(rng: random.Random) -> str:
    return f"U{rng.randint(100000, 999999)}"


def _location_record(address: str, lng: float, lat: float) -> dict[str, Any]:
    return {"address": address, "longitude": float(lng), "latitude": float(lat)}


def _city_prefixed_address(city: str, raw_address: str, poi_name: str) -> str:
    """Ensure address contains the city name for fuzzy_match compatibility.

    Official benchmark format: "省+市+区+路号+POI名". Gaode often returns only
    street-level addresses without the city prefix, causing hotel_search_recommend
    to miss all results when the agent searches by city_name.
    """
    if not raw_address:
        return f"{city}市{poi_name}"
    if city in raw_address:
        return f"{raw_address}{poi_name}"
    return f"{city}市{raw_address}{poi_name}"


def _geocode_city_center(gaode: GaodeClient, city: str) -> dict[str, Any]:
    """Return {address, longitude, latitude} for a city's nominal center.

    Uses Gaode geocode("<city>市政府") as a stable, well-known anchor that yields
    a city-centered coordinate without depending on POI search quirks.
    """
    try:
        rec = gaode.geocode(f"{city}市政府", city=city)
    except Exception as exc:
        raise ServiceDBSynthError(f"geocode failed for {city!r}: {exc}") from exc
    loc = rec.get("location") or ""
    if not isinstance(loc, str) or "," not in loc:
        raise ServiceDBSynthError(f"geocode returned no location for {city!r}: {rec}")
    lng_str, lat_str = loc.split(",", 1)
    address = rec.get("formatted_address") or f"{city}市市中心"
    return _location_record(address, float(lng_str), float(lat_str))


def _geocode_precise_home(gaode: GaodeClient, city: str, address: str) -> dict[str, Any]:
    """Geocode the enriched home address; fall back to city center on miss."""
    try:
        rec = gaode.geocode(address, city=city)
    except Exception:
        return _geocode_city_center(gaode, city)
    loc = rec.get("location") or ""
    if not isinstance(loc, str) or "," not in loc:
        return _geocode_city_center(gaode, city)
    lng_str, lat_str = loc.split(",", 1)
    return _location_record(address, float(lng_str), float(lat_str))


# ===== POI helpers =====

def _search_pois(
    gaode: GaodeClient, anchor: dict[str, Any], keyword: str,
    *, min_results: int, radius: int = 5000, max_records: int = 25,
) -> list[dict[str, Any]]:
    """Return normalized POIs around anchor; escalate radius on shortage."""
    location = f"{anchor['longitude']},{anchor['latitude']}"
    pois: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in (radius, radius * 2, radius * 4):
        try:
            raws = gaode.search_around_all(
                location=location, keywords=keyword,
                radius=r, max_records=max_records, page_size=25,
            )
        except Exception:
            raws = []
        for raw in raws:
            n = gaode.normalize_poi(raw)
            if not n["id"] or n["id"] in seen or not n["name"]:
                continue
            if n["longitude"] is None or n["latitude"] is None:
                continue
            seen.add(n["id"])
            pois.append(n)
        if len(pois) >= min_results:
            break
    if len(pois) < min_results:
        raise ServiceDBSynthError(
            f"Gaode search returned {len(pois)} < {min_results} POIs for "
            f"keyword={keyword!r} anchor={location}."
        )
    return pois


# ===== Hotels =====

def _build_hotels(
    *, city: str, dates: list[_date], rng: random.Random,
    gaode: GaodeClient, dest_anchor: dict[str, Any], seed_id: str,
) -> dict[str, Any]:
    """Generate 4 target hotels + 2 distractors using real Gaode POIs.

    Each hotel has products spanning every date in `dates`.
    """
    pois = _search_pois(gaode, dest_anchor, keyword="酒店", min_results=6)
    rng.shuffle(pois)
    hotels: dict[str, Any] = {}
    p_idx = 1
    h_idx = 1

    def _add_one(poi: dict[str, Any], hotel_type: str) -> None:
        nonlocal p_idx, h_idx
        brand, star, tags = rng.choice(_HOTEL_BRANDS)
        hotel_id = f"{seed_id}_H{h_idx:05d}"
        h_idx += 1
        # Use Gaode POI name when it looks like a hotel; else compose brand+address.
        poi_name = poi.get("name") or ""
        hotel_name = poi_name if "酒店" in poi_name or "宾馆" in poi_name or "客栈" in poi_name \
            else f"{brand}{city}{poi.get('district') or ''}店"
        raw_addr = poi.get("address") or ""
        loc = _location_record(
            _city_prefixed_address(city, raw_addr, hotel_name),
            poi["longitude"], poi["latitude"],
        )
        # Target hotels carry 2-3 room types; distractors carry only 1 to feel sparser.
        n_room_types = rng.randint(2, 3) if hotel_type == "target" else 1
        room_choices = rng.sample(_HOTEL_ROOM_PRESETS, k=n_room_types)
        products: list[dict[str, Any]] = []
        for d in dates:
            for room_type, base_price in room_choices:
                products.append({
                    "product_id": f"{seed_id}_P{p_idx:05d}",
                    "price": max(120, base_price + rng.randint(-60, 80)),
                    "quantity": rng.randint(1, 6) if hotel_type == "target" else rng.randint(0, 2),
                    "date": d.isoformat(),
                    "product_type": hotel_type,
                    "room_type": room_type,
                })
                p_idx += 1
        score = poi.get("rating")
        if score is None:
            score = round(rng.uniform(4.0, 4.8) if hotel_type == "target"
                          else rng.uniform(3.4, 4.2), 1)
        hotels[hotel_id] = {
            "hotel_id": hotel_id,
            "hotel_name": hotel_name,
            "score": float(score),
            "star_rating": star if hotel_type == "target" else max(2, star - 1),
            "location": loc,
            "tags": tags,
            "hotel_type": hotel_type,
            "distraction_reason": "",
            "products": products,
        }
        if hotel_type != "target":
            hotels[hotel_id]["distraction_reason"] = hotel_distraction_reason(
                hotels[hotel_id], rng,
            )

    for poi in pois[:4]:
        _add_one(poi, "target")
    for poi in pois[4:6]:
        _add_one(poi, "distraction")
    return hotels


# ===== Flights / Trains =====

def _city_terminal_anchor(gaode: GaodeClient, city: str, kind: str) -> dict[str, Any]:
    """Anchor for an airport (kind='flight') or train station (kind='train').

    Uses direct geocode on well-known terminal names ("<city>国际机场" /
    "<city>南站" / "<city>东站" / "<city>站"). search_around picks up bus stops
    named "机场巴士" before the actual terminal, so we never use it here.
    """
    if kind == "flight":
        candidates = [
            f"{city}首都国际机场" if city == "北京" else None,
            f"{city}天府国际机场" if city == "成都" else None,
            f"{city}萧山国际机场" if city == "杭州" else None,
            f"{city}国际机场",
            f"{city}机场",
        ]
    else:
        candidates = [
            f"{city}南站",
            f"{city}东站",
            f"{city}北站",
            f"{city}西站",
            f"{city}站",
        ]
    last_err: Exception | None = None
    for q in [c for c in candidates if c]:
        try:
            rec = gaode.geocode(q, city=city)
        except Exception as exc:
            last_err = exc
            continue
        loc = rec.get("location") or ""
        if not isinstance(loc, str) or "," not in loc:
            continue
        lng_str, lat_str = loc.split(",", 1)
        return _location_record(
            rec.get("formatted_address") or q,
            float(lng_str), float(lat_str),
        )
    raise ServiceDBSynthError(
        f"could not anchor {kind} terminal for city={city!r}; "
        f"tried {candidates}, last_err={last_err}"
    )


def _build_transport_pair(
    *, kind: str, dep_city: str, arr_city: str,
    outbound_date: _date, return_date: _date,
    rng: random.Random, gaode: GaodeClient, seed_id: str,
) -> dict[str, Any]:
    """Generate outbound + return + 2 distractor flights/trains using real
    airport / station POIs for the dep/arr cities.
    """
    out: dict[str, Any] = {}
    p_idx = 1
    s_idx = 1

    dep_loc = _city_terminal_anchor(gaode, dep_city, kind)
    arr_loc = _city_terminal_anchor(gaode, arr_city, kind)

    def _gen_one(dep: str, arr: str, dep_anchor: dict[str, Any],
                 arr_anchor: dict[str, Any], the_date: _date,
                 kind_type: str) -> None:
        nonlocal p_idx, s_idx
        if kind == "flight":
            airline_code, _ = rng.choice(_FLIGHT_AIRLINES)
            number = f"{airline_code}{rng.randint(1000, 9999)}"
            id_prefix = "F"
            dep_loc_key = "departure_airport_location"
            arr_loc_key = "arrival_airport_location"
        else:
            # Target trains use high-speed prefixes (G/D) so「坐高铁」requests are
            # satisfiable; distractors may use slower classes (Z/T/K), which makes
            # a natural「车型不符」distractor. A flat random prefix used to hand a
            # K-class (普速) train as the only target on a「来回都要坐高铁」task,
            # so the agent correctly found no 高铁 and the task became unsolvable.
            prefix = rng.choice(_TRAIN_PREFIXES_HSR if kind_type == "target"
                                else _TRAIN_PREFIXES_SLOW)
            number = f"{prefix}{rng.randint(100, 9999)}"
            id_prefix = "T"
            dep_loc_key = "departure_station_location"
            arr_loc_key = "arrival_station_location"
        record_id = f"{seed_id}_{id_prefix}{s_idx:05d}"
        s_idx += 1

        dep_hour = rng.randint(7, 20)
        dur_h = rng.randint(2, 5)
        dep_time = f"{dep_hour:02d}:{rng.choice(['00','15','30','45'])}"
        arr_hour = (dep_hour + dur_h) % 24
        arr_time = f"{arr_hour:02d}:{rng.choice(['00','15','30','45'])}"

        seat_presets = _FLIGHT_SEAT_TYPES if kind == "flight" else _TRAIN_SEAT_TYPES
        base_price = rng.randint(380, 980) if kind == "flight" else rng.randint(180, 580)
        products = []
        for seat_type, multiplier in seat_presets:
            products.append({
                "product_id": f"{seed_id}_P{p_idx:05d}",
                "price": int(base_price * multiplier),
                "quantity": rng.randint(8, 30) if kind_type == "target"
                            else rng.randint(1, 6),
                "date": the_date.isoformat(),
                "product_type": kind_type,
                "seat_type": seat_type,
            })
            p_idx += 1

        # Surface the car class as a tag (高铁 for G, 动车 for D, else 普速) so the
        # train type is discoverable via tags, not only the train_number prefix.
        if kind == "train":
            cls_tag = {"G": "高铁", "D": "动车"}.get(number[0], "普速")
            tags = [cls_tag] + rng.sample(["准点", "餐食", "wifi", "无中转"], k=1)
        else:
            tags = rng.sample(["准点", "餐食", "wifi", "无中转", "经停一站"], k=2)
        record = {
            f"{kind}_id": record_id,
            f"{kind}_number": number,
            "departure_city": dep,
            "arrival_city": arr,
            dep_loc_key: dep_anchor,
            arr_loc_key: arr_anchor,
            "departure_time": dep_time,
            "arrival_time": arr_time,
            "tags": tags,
            f"{kind}_type": kind_type,
            "distraction_reason": "",
            "products": products,
        }
        if kind_type != "target":
            record["distraction_reason"] = transport_distraction_reason(record, kind, rng)
        out[record_id] = record

    _gen_one(dep_city, arr_city, dep_loc, arr_loc, outbound_date, "target")
    _gen_one(arr_city, dep_city, arr_loc, dep_loc, return_date, "target")
    _gen_one(dep_city, arr_city, dep_loc, arr_loc,
             outbound_date + timedelta(days=1), "distraction")
    _gen_one(arr_city, dep_city, arr_loc, dep_loc,
             return_date + timedelta(days=1), "distraction")
    return out


# ===== Attractions =====

def _build_attractions(
    *, city: str, dates: list[_date], rng: random.Random,
    gaode: GaodeClient, dest_anchor: dict[str, Any], seed_id: str,
) -> dict[str, Any]:
    """Pull real attraction POIs in destination city + 1 cross-city distractor."""
    pois = _search_pois(gaode, dest_anchor, keyword="景点", min_results=3, max_records=15)
    rng.shuffle(pois)
    attractions: dict[str, Any] = {}
    a_idx = 1
    p_idx = 1

    def _add_one(poi: dict[str, Any], a_type: str) -> None:
        nonlocal a_idx, p_idx
        a_id = f"{seed_id}_A{a_idx:05d}"
        a_idx += 1
        raw_addr = poi.get("address") or ""
        loc = _location_record(
            _city_prefixed_address(city, raw_addr, poi["name"]),
            poi["longitude"], poi["latitude"],
        )
        base_price = int(poi.get("cost") or 0)
        if base_price <= 0:
            # Target attractions must be paid so "购买 N 张门票" rubrics are
            # satisfiable; a free (price=0) target produces tasks where the agent
            # correctly books nothing yet the rubric demands ticket purchases.
            # Free attractions still occur as distractors.
            if a_type == "target":
                base_price = rng.choice([30, 50, 80, 120, 180])
            else:
                base_price = rng.choice([0, 30, 50, 80, 120, 180])
        opening_hours = poi.get("open_time") or rng.choice(
            ["08:00-17:00", "08:30-17:30", "09:00-18:00", "08:00-18:00", "全天"]
        )
        products = []
        for d in dates:
            for ticket_type, mult in [("成人票", 1.0), ("儿童票", 0.5), ("老年票", 0.6)]:
                products.append({
                    "product_id": f"{seed_id}_P{p_idx:05d}",
                    "price": int(base_price * mult) if base_price > 0 else 0,
                    "quantity": rng.randint(50, 200) if a_type == "target" else rng.randint(20, 80),
                    "date": d.isoformat(),
                    "product_type": a_type,
                    "ticket_type": ticket_type,
                })
                p_idx += 1
        score = poi.get("rating")
        if score is None:
            score = round(rng.uniform(4.2, 4.8), 1)
        attractions[a_id] = {
            "attraction_id": a_id,
            "attraction_name": poi["name"],
            "location": loc,
            "description": poi.get("type") or f"{city}景点",
            "score": float(score),
            "opening_hours": opening_hours,
            "ticket_price": float(base_price),
            "attraction_type": a_type,
            "distraction_reason": "",
            "products": products,
        }
        if a_type != "target":
            attractions[a_id]["distraction_reason"] = attraction_distraction_reason(
                attractions[a_id], city, rng,
            )

    for poi in pois[:3]:
        _add_one(poi, "target")
    # 1 distractor: search a different city's first attraction
    other_city = next(c for c in _FALLBACK_CITIES if c != city)
    try:
        other_anchor = _geocode_city_center(gaode, other_city)
        other_pois = _search_pois(gaode, other_anchor, keyword="景点", min_results=1)
        _add_one(other_pois[0], "distraction")
    except ServiceDBSynthError:
        # Distractor is best-effort; skip if we can't ground it without aborting
        # the whole task synthesis.
        pass
    return attractions


# ===== Initial Orders =====

def _build_initial_orders(
    *, bp: dict[str, Any], user_id: str, seed_id: str,
    hotels: dict[str, Any], flights: dict[str, Any],
    trains: dict[str, Any], attractions: dict[str, Any],
    trip_dates: list[_date], rng: random.Random,
) -> dict[str, Any]:
    """Build pre-existing orders for history/cancel/no_pay/modify sub_types.

    Returns {} for fresh_all_paid sub_types (no history needed).
    For other skeletons, constructs realistic orders referencing real entities
    in the environment, matching the official benchmark schema.
    """
    ini_count = bp.get("ini_orders_count", 0)
    cancel_pattern = bp.get("cancel_pattern")
    unpaid_product = bp.get("unpaid_product")
    modify_target = bp.get("modify_target")
    sub_type = bp.get("sub_type", "")

    if ini_count == 0 and not cancel_pattern and not unpaid_product and not modify_target:
        return {}

    orders: dict[str, Any] = {}
    o_idx = 1

    def _make_order_id() -> str:
        nonlocal o_idx
        oid = f"{seed_id}_O{o_idx:05d}"
        o_idx += 1
        return oid

    env_time_str = datetime.combine(
        trip_dates[0] - timedelta(days=rng.randint(7, 30)),
        datetime.min.time().replace(hour=rng.randint(9, 18), minute=rng.randint(0, 59)),
    ).strftime("%Y-%m-%d %H:%M:%S")

    # Collect target entities for order generation
    target_hotels = [(hid, h) for hid, h in hotels.items() if h.get("hotel_type") == "target"]
    target_attractions = [(aid, a) for aid, a in attractions.items() if a.get("attraction_type") == "target"]
    target_trains = list(trains.items())
    target_flights = list(flights.items())

    def _random_create_time() -> str:
        days_ago = rng.randint(1, 60)
        dt = datetime.combine(
            trip_dates[0] - timedelta(days=days_ago),
            datetime.min.time().replace(hour=rng.randint(8, 22), minute=rng.randint(0, 59)),
        )
        return dt.strftime("%Y-%m-%d %H:%M:%S")

    def _make_hotel_order(hotel_id: str, hotel: dict, status: str = "paid") -> dict:
        products = [p for p in hotel.get("products", []) if p.get("product_type") == "target"]
        if not products:
            products = hotel.get("products", [])
        chosen = rng.choice(products) if products else {}
        create_time = _random_create_time()
        oid = _make_order_id()
        return {
            "order_id": oid,
            "order_type": "hotel",
            "user_id": user_id,
            "store_id": hotel_id,
            "note": "",
            "location": None,
            "dispatch_time": "",
            "shipping_time": None,
            "delivery_time": "",
            "total_price": chosen.get("price", 300),
            "create_time": create_time,
            "update_time": create_time,
            "status": status,
            "products": [{
                "product_id": chosen.get("product_id", f"{seed_id}_P99999"),
                "price": chosen.get("price", 300),
                "quantity": 1,
                "date": chosen.get("date", trip_dates[0].isoformat()),
                "room_type": chosen.get("room_type", "标准大床房"),
            }],
        }

    def _make_train_order(train_id: str, train: dict, status: str = "paid") -> dict:
        products = train.get("products", [])
        chosen = rng.choice(products) if products else {}
        create_time = _random_create_time()
        oid = _make_order_id()
        return {
            "order_id": oid,
            "order_type": "train",
            "user_id": user_id,
            "store_id": train_id,
            "note": "",
            "location": None,
            "dispatch_time": "",
            "shipping_time": None,
            "delivery_time": "",
            "total_price": chosen.get("price", 200),
            "create_time": create_time,
            "update_time": create_time,
            "status": status,
            "products": [{
                "product_id": chosen.get("product_id", f"{seed_id}_P99999"),
                "price": chosen.get("price", 200),
                "quantity": 1,
                "date": chosen.get("date", trip_dates[0].isoformat()),
                "seat_type": chosen.get("seat_type", "二等座"),
            }],
        }

    def _make_flight_order(flight_id: str, flight: dict, status: str = "paid") -> dict:
        products = flight.get("products", [])
        chosen = rng.choice(products) if products else {}
        create_time = _random_create_time()
        oid = _make_order_id()
        return {
            "order_id": oid,
            "order_type": "flight",
            "user_id": user_id,
            "store_id": flight_id,
            "note": "",
            "location": None,
            "dispatch_time": "",
            "shipping_time": None,
            "delivery_time": "",
            "total_price": chosen.get("price", 800),
            "create_time": create_time,
            "update_time": create_time,
            "status": status,
            "products": [{
                "product_id": chosen.get("product_id", f"{seed_id}_P99999"),
                "price": chosen.get("price", 800),
                "quantity": 1,
                "date": chosen.get("date", trip_dates[0].isoformat()),
                "seat_type": chosen.get("seat_type", "经济舱"),
            }],
        }

    def _make_attraction_order(attraction_id: str, attraction: dict, status: str = "paid") -> dict:
        products = [p for p in attraction.get("products", []) if p.get("product_type") == "target"]
        if not products:
            products = attraction.get("products", [])
        chosen = rng.choice(products) if products else {}
        create_time = _random_create_time()
        oid = _make_order_id()
        return {
            "order_id": oid,
            "order_type": "attraction",
            "user_id": user_id,
            "store_id": attraction_id,
            "note": "",
            "location": None,
            "dispatch_time": "",
            "shipping_time": None,
            "delivery_time": "",
            "total_price": chosen.get("price", 80),
            "create_time": create_time,
            "update_time": create_time,
            "status": status,
            "products": [{
                "product_id": chosen.get("product_id", f"{seed_id}_P99999"),
                "price": chosen.get("price", 80),
                "quantity": 1,
                "date": chosen.get("date", trip_dates[0].isoformat()),
                "ticket_type": chosen.get("ticket_type", "成人票"),
            }],
        }

    # --- Generate orders based on sub_type semantics ---

    if cancel_pattern or modify_target:
        # Cancel/modify scenarios: need 1-N paid orders the agent must cancel
        # (modify = cancel old + book new). For modify_transport_repay, the
        # pre-existing order MUST be the transport type named by modify_target
        # (flight/train) so the agent can 改签 it; a hotel order can't be 改签交通.
        n_orders = ini_count if ini_count > 0 else rng.randint(1, 3)
        pool = []
        if target_trains:
            pool.append(("train", target_trains))
        if target_flights:
            pool.append(("flight", target_flights))
        if target_hotels:
            pool.append(("hotel", target_hotels))

        # modify scenarios: guarantee at least one pre-existing order of the
        # modify_target transport type, so the cancel+create 改签 pair is feasible.
        forced_first = None
        if modify_target in ("flight", "train"):
            avail = {t for t, _ in pool}
            if modify_target in avail:
                forced_first = modify_target
            elif "train" in avail or "flight" in avail:
                forced_first = "train" if "train" in avail else "flight"

        for i in range(n_orders):
            if not pool:
                break
            if i == 0 and forced_first:
                otype = forced_first
                entities = dict(pool)[otype]
            else:
                otype, entities = rng.choice(pool)
            eid, entity = rng.choice(entities)
            if otype == "train":
                order = _make_train_order(eid, entity, "paid")
            elif otype == "flight":
                order = _make_flight_order(eid, entity, "paid")
            else:
                order = _make_hotel_order(eid, entity, "paid")
            orders[order["order_id"]] = order

    elif unpaid_product:
        # No-pay scenarios: N orders with mixed paid/unpaid status
        n_orders = ini_count if ini_count > 0 else rng.randint(2, 4)
        all_unpaid = (sub_type == "no_pay_all")

        # Build a pool of all order types for diversity
        pool = []
        if target_hotels:
            pool.append(("hotel", target_hotels, _make_hotel_order))
        if target_attractions:
            pool.append(("attraction", target_attractions, _make_attraction_order))
        if target_trains:
            pool.append(("train", target_trains, _make_train_order))
        if target_flights:
            pool.append(("flight", target_flights, _make_flight_order))

        if not pool:
            return {}

        # 1. Generate N orders with diverse types
        chosen_orders = []
        for _ in range(n_orders):
            otype, entities, factory = rng.choice(pool)
            eid, entity = rng.choice(entities)
            chosen_orders.append((otype, eid, entity, factory))

        # 2. Decide which orders are unpaid
        if all_unpaid:
            unpaid_indices = set(range(n_orders))
        else:
            # no_pay_partial: prioritize unpaid_product type for unpaid status
            candidates = [i for i, (t, _, _, _) in enumerate(chosen_orders) if t == unpaid_product]
            if not candidates:
                candidates = list(range(n_orders))
            target_unpaid = max(1, n_orders // 3)
            unpaid_indices = set(rng.sample(candidates, k=min(target_unpaid, len(candidates))))

        # 3. Generate orders with assigned status
        for i, (otype, eid, entity, factory) in enumerate(chosen_orders):
            status = "unpaid" if i in unpaid_indices else "paid"
            order = factory(eid, entity, status)
            orders[order["order_id"]] = order

    elif ini_count > 0:
        # History scenarios: N paid orders as background context
        is_referenced = (sub_type == "history_referenced")
        all_entities = []
        if target_hotels:
            all_entities.extend([("hotel", hid, h) for hid, h in target_hotels])
        if target_trains:
            all_entities.extend([("train", tid, t) for tid, t in target_trains])
        if target_flights:
            all_entities.extend([("flight", fid, f) for fid, f in target_flights])
        if target_attractions:
            all_entities.extend([("attraction", aid, a) for aid, a in target_attractions])

        if not all_entities:
            return {}

        # Allow entity reuse to hit ini_count target (P1-B fix)
        for i in range(ini_count):
            otype, eid, entity = rng.choice(all_entities)
            if otype == "hotel":
                order = _make_hotel_order(eid, entity, "paid")
            elif otype == "train":
                order = _make_train_order(eid, entity, "paid")
            elif otype == "flight":
                order = _make_flight_order(eid, entity, "paid")
            else:
                order = _make_attraction_order(eid, entity, "paid")

            # P1-C: Mark trip-related orders for history_referenced
            if is_referenced and i < max(1, ini_count // 2):
                order["_reference_marker"] = "trip_related"

            orders[order["order_id"]] = order

    return orders


# ===== Weather / Location / UHB =====

def _build_weather(
    cities: list[str], dates: list[_date], rng: random.Random,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for city in cities:
        for d in dates:
            month = d.month
            if month in (6, 7, 8):
                t_lo = rng.randint(22, 28)
                t_hi = t_lo + rng.randint(5, 10)
                categories = _WEATHER_SUMMER
            elif month in (12, 1, 2):
                t_lo = rng.randint(-5, 8)
                t_hi = t_lo + rng.randint(5, 10)
                categories = _WEATHER_WINTER
            else:
                t_lo = rng.randint(10, 20)
                t_hi = t_lo + rng.randint(5, 10)
                categories = _WEATHER_SPRING_AUTUMN
            out.append({
                "city": city,
                "category": rng.choice(categories),
                "datetime": d.isoformat(),
                "temperature": [t_lo, t_hi],
                "humidity": rng.randint(45, 88),
            })
    return out


def _build_location(
    home_anchor: dict[str, Any], dest_anchor: dict[str, Any], *, dest_city: str,
) -> list[dict[str, Any]]:
    return [home_anchor, dest_anchor]
