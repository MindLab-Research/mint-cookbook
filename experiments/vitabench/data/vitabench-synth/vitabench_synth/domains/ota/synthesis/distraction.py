"""OTA distraction-reason synthesis (Round 3).

Distractors are created at service_db time — *before* the LLM writes the task's
concrete requirements — so we cannot ground reasons to "用户要求 X" the way the
official tasks do. Instead we ground each reason to the distractor entity's own
attributes (star/brand/price/time/city/type), which is deterministic, varied,
and still a real discrimination signal: the reason names a concrete attribute
the agent can check against the user request.

Official reason styles we approximate (sampled from reference ota tasks):
  hotels:     "四星级酒店，超出三星级要求" / "位置相对较远，交通不够便利" / "没有停车场"
  transport:  "到达时间晚于18:00要求" / "深夜航班，不适合老年人出行" / "用户需要火车票而非机票"
  attraction: "属于公园类景点，不是用户偏好的自然景观类型" / "门票价格较高，可能超出剩余预算"

Each generator returns a single concrete reason string grounded in the entity it
is given, never an abstract "可能不合适" placeholder.
"""

from __future__ import annotations

import random
from typing import Any


# ===== Hotels =====

def hotel_distraction_reason(hotel: dict[str, Any], rng: random.Random) -> str:
    """Ground a hotel distractor reason in its star / brand / score / location."""
    candidates: list[str] = []

    star = hotel.get("star_rating")
    if isinstance(star, (int, float)):
        if star >= 4:
            candidates.append(f"{int(star)}星级酒店，档次高于目标需求且价格偏高")
        elif star <= 2:
            candidates.append(f"仅{int(star)}星级，设施档次低于出行要求")

    score = hotel.get("score")
    if isinstance(score, (int, float)) and score < 4.0:
        candidates.append(f"用户评分仅 {score}，口碑低于同区域其他选择")

    name = hotel.get("hotel_name") or ""
    if name:
        candidates.append(f"{name} 位置相对偏远，距离行程核心区域交通不便")

    tags = hotel.get("tags") or []
    missing = [t for t in ("停车场", "早餐", "健身房", "游泳池") if t not in tags]
    if missing:
        candidates.append(f"不提供{rng.choice(missing)}等设施，不满足用户偏好")

    candidates.append("品牌非用户常住偏好，且无会员权益")

    return rng.choice(candidates)


# ===== Flights / Trains =====

def transport_distraction_reason(
    record: dict[str, Any], kind: str, rng: random.Random,
) -> str:
    """Ground a flight/train distractor reason in its time / date / type."""
    mode = "航班" if kind == "flight" else "车次"
    other_mode = "火车票" if kind == "flight" else "机票"
    candidates: list[str] = []

    dep_time = record.get("departure_time") or ""
    arr_time = record.get("arrival_time") or ""
    if dep_time:
        hour = int(dep_time.split(":", 1)[0]) if ":" in dep_time else -1
        if hour >= 0 and hour < 8:
            candidates.append(f"{dep_time} 发车过早，不符合用户出发时间安排")
        elif hour >= 20:
            candidates.append(f"{dep_time} 为深夜出发，不便出行")
    if arr_time:
        hour = int(arr_time.split(":", 1)[0]) if ":" in arr_time else -1
        if hour >= 0 and (hour >= 22 or hour < 6):
            candidates.append(f"{arr_time} 深夜到达，不方便接送与入住")
        elif hour >= 18:
            candidates.append(f"到达时间 {arr_time} 晚于用户要求的时段")

    # Date offset: distractors are seeded one day off the trip dates.
    products = record.get("products") or []
    if products:
        date = products[0].get("date")
        if date:
            candidates.append(f"该{mode}日期为 {date}，与用户行程日期不一致")

    candidates.append(f"用户本次行程需要{other_mode}，而非{mode}")
    candidates.append(f"该{mode}行程耗时较长，不符合用户对时效的要求")

    return rng.choice(candidates)


# ===== Attractions =====

def attraction_distraction_reason(
    attraction: dict[str, Any], target_city: str, rng: random.Random,
) -> str:
    """Ground an attraction distractor reason in its city / type / price."""
    candidates: list[str] = []

    loc = attraction.get("location") or {}
    addr = loc.get("address") or ""
    if target_city and target_city not in addr:
        candidates.append(f"该景点不在目标城市 {target_city}，超出本次行程范围")

    desc = attraction.get("description") or ""
    if desc and desc not in ("", "景点"):
        candidates.append(f"属于「{desc}」类景点，不符合用户偏好的景点类型")

    price = attraction.get("ticket_price")
    if isinstance(price, (int, float)) and price >= 120:
        candidates.append(f"门票 {int(price)} 元偏高，可能超出剩余预算")

    score = attraction.get("score")
    if isinstance(score, (int, float)) and score < 4.3:
        candidates.append(f"评分仅 {score}，热度低于行程中的其他景点")

    candidates.append("游玩时长与开放时间不契合用户的行程安排")

    return rng.choice(candidates)
