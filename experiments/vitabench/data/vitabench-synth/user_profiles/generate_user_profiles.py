from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def normalize(weights: dict[str, float]) -> dict[str, float]:
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("weights total must be > 0")
    return {k: v / total for k, v in weights.items()}


def weighted_choice(rng: random.Random, probs: dict[str, float]) -> str:
    items = list(probs.items())
    values = [k for k, _ in items]
    weights = [w for _, w in items]
    return rng.choices(values, weights=weights, k=1)[0]


def rank_decay_probs(options: list[str], decay: float) -> dict[str, float]:
    # front options get slightly larger probability; all options remain sample-able
    weights: dict[str, float] = {}
    for i, opt in enumerate(options):
        weights[opt] = decay**i
    return normalize(weights)


def boost_and_normalize(
    options: list[str], base_decay: float, boosts: dict[str, float]
) -> dict[str, float]:
    probs = rank_decay_probs(options, base_decay)
    boosted = {opt: probs[opt] * boosts.get(opt, 1.0) for opt in options}
    return normalize(boosted)


def build_probability_table(options: dict) -> dict:
    occupations: list[str] = options["职业"]
    diet_tags: list[str] = options["饮食禁忌"]
    personalities: list[str] = options["性格"]

    occupation_boosts = {
        "工程师": 2.0,
        "算法工程师": 1.6,
        "全栈工程师": 1.5,
        "产品经理": 1.4,
        "教师": 1.3,
        "医生": 1.4,
        "护士": 1.3,
        "销售": 1.3,
        "学生": 1.8,
        "自由职业": 1.2,
        "运营经理": 1.2,
    }
    diet_boosts = {
        "无禁忌": 10.0,
        "忌辣": 2.3,
        "忌酒精": 2.0,
        "忌咖啡因": 2.0,
        "忌高糖": 1.8,
        "忌高盐": 1.6,
        "忌油炸": 1.7,
        "忌海鲜": 1.5,
        "清真饮食": 1.3,
        "素食": 1.3,
        "蛋奶素": 1.1,
        "纯素": 1.0,
    }
    personality_boosts = {
        "性格温和配合度高，善于倾听和理解": 1.35,
        "逻辑思维强，喜欢分析和质疑，追求准确": 1.25,
        "做事急躁，经常催促，缺乏耐心等待过程": 1.2,
        "注重性价比，花费敏感，倾向多平台比价": 1.2,
        "品质优先，愿意溢价，强调品牌与口碑": 1.2,
    }

    table = {
        "职业": boost_and_normalize(
            occupations, base_decay=0.992, boosts=occupation_boosts
        ),
        "饮食禁忌": boost_and_normalize(diet_tags, base_decay=0.985, boosts=diet_boosts),
        "性格": boost_and_normalize(
            personalities, base_decay=0.996, boosts=personality_boosts
        ),
        "性别": {"女": 0.52, "男": 0.48},
        "年龄段": {
            "15~20": 0.08,
            "20~25": 0.15,
            "25~30": 0.25,
            "30~35": 0.24,
            "35~40": 0.15,
            "40~45": 0.08,
            "45~50": 0.03,
            "50~55": 0.015,
            "55~60": 0.005,
        },
        "家庭情况": {
            "单身": 0.12,
            "已婚": 0.03,
            "情侣": 0.22,
            "情侣同居": 0.03,
            "有娃": 0.34,
            "有娃,有老人": 0.03,
            "有孩": 0.02,
            "有宠": 0.08,
            "有老人": 0.08,
            "未知": 0.01,
            "独居": 0.04,
        },
        # keep city near-uniform; first cities are slightly more frequent
        "常住地": rank_decay_probs(options["常住地"], decay=0.998),
    }
    return table


def sample_diet_tags(
    rng: random.Random, diet_probs: dict[str, float], max_tags: int = 3
) -> str:
    non_none = {k: v for k, v in diet_probs.items() if k != "无禁忌"}
    mode = rng.choices(["none", "single", "double", "triple"], weights=[0.28, 0.5, 0.18, 0.04], k=1)[0]

    if mode == "none":
        return "无禁忌"

    k = {"single": 1, "double": 2, "triple": 3}[mode]
    k = min(k, max_tags)

    picked: list[str] = []
    candidates = non_none.copy()
    for _ in range(k):
        if not candidates:
            break
        tag = weighted_choice(rng, normalize(candidates))
        picked.append(tag)
        candidates.pop(tag, None)

    # simple conflict cleanup
    if "素食" in picked and "纯素" in picked:
        picked.remove("素食")
    if "纯素" in picked and "蛋奶素" in picked:
        picked.remove("蛋奶素")
    if "忌辣" in picked and "忌重辣" in picked:
        picked.remove("忌辣")

    return ",".join(picked) if picked else "无禁忌"


def make_user_profile(
    idx: int, rng: random.Random, options: dict, probs: dict
) -> dict[str, str]:
    city = weighted_choice(rng, probs["常住地"])
    profile = {
        "用户id": f"U{idx:06d}",
        "职业": weighted_choice(rng, probs["职业"]),
        "性别": weighted_choice(rng, probs["性别"]),
        "年龄段": weighted_choice(rng, probs["年龄段"]),
        "常住地": city,
        "家庭住址": "",
        "工作地址": "",
        "饮食禁忌": sample_diet_tags(rng, probs["饮食禁忌"]),
        "家庭情况": weighted_choice(rng, probs["家庭情况"]),
        "性格": weighted_choice(rng, probs["性格"]),
    }
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch generate user profiles.")
    parser.add_argument(
        "--profile-options",
        default="user_profile_expand.json",
        help="Path to profile options json.",
    )
    parser.add_argument(
        "--output",
        default="generated_user_profiles.json",
        help="Output path for generated profiles.",
    )
    parser.add_argument(
        "--prob-output",
        default="user_profile_probabilities.json",
        help="Output path for probability table.",
    )
    parser.add_argument("--count", type=int, default=200, help="Number of profiles.")
    parser.add_argument("--seed", type=int, default=20260427, help="Random seed.")
    args = parser.parse_args()

    options_path = Path(args.profile_options)
    if not options_path.exists():
        raise FileNotFoundError(f"options file not found: {options_path}")

    raw = json.loads(options_path.read_text(encoding="utf-8"))
    options = raw["normalized_field_options"]

    probs = build_probability_table(options)

    rng = random.Random(args.seed)
    profiles = [
        make_user_profile(i + 1, rng, options, probs) for i in range(args.count)
    ]

    prob_output = {
        "seed": args.seed,
        "probabilities": {
            field: [
                {"option": option, "probability": round(prob, 6)}
                for option, prob in sorted(dist.items(), key=lambda x: x[1], reverse=True)
            ]
            for field, dist in probs.items()
        },
    }
    Path(args.prob_output).write_text(
        json.dumps(prob_output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    generated_output = {
        "seed": args.seed,
        "count": args.count,
        "profiles": profiles,
    }
    Path(args.output).write_text(
        json.dumps(generated_output, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"probability table saved: {args.prob_output}")
    print(f"generated profiles saved: {args.output}")


if __name__ == "__main__":
    main()
