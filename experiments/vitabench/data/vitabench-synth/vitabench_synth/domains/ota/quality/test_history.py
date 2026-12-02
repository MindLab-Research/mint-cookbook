"""Unit tests for OTA user_historical_behaviors synthesis.

Covers the public builder ``build_ota_history`` in ``history.py``:
schema completeness, percentage normalization, transport schema, and the
profile-conditioned distribution skews (price band, scenic, brand tier).

Run from the experiment root with::

    PYTHONPATH=. python3 -m pytest \
        vitabench_synth/domains/ota/quality/test_history.py -v
"""

from __future__ import annotations

import random
import unittest

from vitabench_synth.domains.ota.quality.history import (
    _BRANDS_ECONOMY,
    _BRANDS_LUXURY,
    _ROUTE_CITIES,
    _TRANSPORT_MODES,
    build_ota_history,
)

# Field groups expected on every generated history.
_BASE_FIELDS = ["用户id", "职业", "性别", "年龄段", "常住地", "家庭住址", "工作地址"]
_OTA_FIELDS = [
    "常消费酒店价格带",
    "常浏览酒店档次",
    "已支付品牌情况",
    "已支付交通情况",
    "景区消费情况",
]
# The three OTA fields whose values are percentage dicts (sum to 100%).
_PERCENT_FIELDS = ["常浏览酒店档次", "已支付品牌情况", "景区消费情况"]

_HOME_CITY = "北京"


def _profile(**overrides) -> dict:
    """A minimal-but-complete enriched profile with optional field overrides."""
    base = {
        "用户id": "u_001",
        "职业": "产品经理",
        "性别": "女",
        "年龄段": "30~35",
        "常住地": "北京",
        "家庭住址": "北京市朝阳区xx路1号",
        "工作地址": "北京市海淀区yy路2号",
        "家庭情况": "已婚无孩",
    }
    base.update(overrides)
    return base


def _pct_to_int(value: str) -> int:
    """'37%' -> 37."""
    return int(value.rstrip("%"))


class TestOtaHistory(unittest.TestCase):
    def test_all_five_history_fields_present(self):
        """Every generated history carries all 7 base + 5 OTA fields."""
        for seed in range(20):
            rng = random.Random(seed)
            history = build_ota_history(_profile(), _HOME_CITY, rng)
            for field in _BASE_FIELDS:
                self.assertIn(field, history, f"missing base field {field}")
            for field in _OTA_FIELDS:
                self.assertIn(field, history, f"missing OTA field {field}")
            # Spot-check the value kinds.
            self.assertIsInstance(history["常消费酒店价格带"], str)
            for field in _PERCENT_FIELDS:
                self.assertIsInstance(history[field], dict)
            self.assertIsInstance(history["已支付交通情况"], dict)

    def test_percentages_sum_to_100(self):
        """The three percent dicts each sum to exactly 100 after stripping '%'."""
        for seed in range(50):
            rng = random.Random(seed)
            # Vary the profile so different price bands / windows get exercised.
            occ = ["学生", "技术总监", "产品经理", "医生"][seed % 4]
            history = build_ota_history(_profile(职业=occ), _HOME_CITY, rng)
            for field in _PERCENT_FIELDS:
                dist = history[field]
                self.assertTrue(dist, f"{field} is empty")
                total = sum(_pct_to_int(v) for v in dist.values())
                self.assertEqual(
                    total, 100,
                    f"{field} percentages sum to {total}, not 100 (seed={seed})",
                )
                # Each percentage should be a positive integer-as-string with '%'.
                for v in dist.values():
                    self.assertTrue(v.endswith("%"), f"{field} value {v!r} lacks '%'")
                    self.assertGreaterEqual(_pct_to_int(v), 0)

    def test_transport_history_schema(self):
        """已支付交通情况: route -> {价格范围, 交通方式}; valid modes; key prefix."""
        valid_modes = set(_TRANSPORT_MODES)
        route_cities = set(_ROUTE_CITIES)
        for seed in range(20):
            rng = random.Random(seed)
            history = build_ota_history(_profile(), _HOME_CITY, rng)
            transport = history["已支付交通情况"]
            self.assertIsInstance(transport, dict)
            self.assertGreater(len(transport), 0, "transport history is empty")
            for route, detail in transport.items():
                self.assertIsInstance(detail, dict)
                self.assertEqual(
                    set(detail.keys()), {"价格范围", "交通方式"},
                    f"unexpected transport keys: {set(detail.keys())}",
                )
                self.assertIn(
                    detail["交通方式"], valid_modes,
                    f"invalid transport mode {detail['交通方式']!r}",
                )
                # Route key format: "<home_city>-<dest>".
                self.assertTrue(
                    route.startswith(f"{_HOME_CITY}-"),
                    f"route {route!r} does not start with '{_HOME_CITY}-'",
                )
                dest = route[len(_HOME_CITY) + 1:]
                self.assertNotEqual(dest, _HOME_CITY, "route destination equals home")
                self.assertIn(
                    dest, route_cities,
                    f"route destination {dest!r} not a known route city",
                )

    def test_price_band_conditioning(self):
        """Students skew to low price bands; high earners skew to high bands."""
        low_bands = {"200~400元", "300~500元"}
        high_bands = {"800~1500元", "1500元以上"}
        n = 200

        student = _profile(职业="学生", 年龄段="20~25", 家庭情况="单身")
        rich = _profile(职业="技术总监", 年龄段="40~45", 家庭情况="有娃")

        student_rng = random.Random(101)
        rich_rng = random.Random(202)

        student_low = student_high = 0
        rich_low = rich_high = 0
        for _ in range(n):
            sb = build_ota_history(student, _HOME_CITY, student_rng)["常消费酒店价格带"]
            rb = build_ota_history(rich, _HOME_CITY, rich_rng)["常消费酒店价格带"]
            student_low += sb in low_bands
            student_high += sb in high_bands
            rich_low += rb in low_bands
            rich_high += rb in high_bands

        # Student picks low bands far more often than the high earner.
        self.assertGreater(
            student_low / n, rich_low / n,
            f"student low-band rate {student_low}/{n} not > rich {rich_low}/{n}",
        )
        # High earner picks high bands far more often than the student.
        self.assertGreater(
            rich_high / n, student_high / n,
            f"rich high-band rate {rich_high}/{n} not > student {student_high}/{n}",
        )

    def test_family_scenic_conditioning(self):
        """Families-with-kids include theme-park/zoo scenic types far more often."""
        kid_types = {"主题乐园", "动物园"}
        n = 100

        family = _profile(家庭情况="已婚有娃")
        single = _profile(家庭情况="单身无孩")

        family_rng = random.Random(303)
        single_rng = random.Random(404)

        family_hits = single_hits = 0
        for _ in range(n):
            fs = build_ota_history(family, _HOME_CITY, family_rng)["景区消费情况"]
            ss = build_ota_history(single, _HOME_CITY, single_rng)["景区消费情况"]
            family_hits += bool(kid_types & set(fs.keys()))
            single_hits += bool(kid_types & set(ss.keys()))

        self.assertGreater(
            family_hits / n, single_hits / n,
            f"family kid-scenic rate {family_hits}/{n} "
            f"not > single {single_hits}/{n}",
        )

    def test_brands_match_price_tier(self):
        """Brand pool tracks the realized price band: high bands -> luxury,
        low/mid bands -> never luxury and economy bands surface economy brands.

        The builder maps band -> brand pool deterministically, so we bucket many
        generated histories by their *realized* 常消费酒店价格带 and assert the
        membership invariants directly (no fragile rate comparison)."""
        luxury = set(_BRANDS_LUXURY)
        economy = set(_BRANDS_ECONOMY)
        high_bands = {"800~1500元", "1500元以上"}
        lowest_band = "200~400元"

        # Drive a wide spread of bands across both profile extremes.
        profiles = [
            _profile(职业="技术总监", 年龄段="50~55", 家庭情况="有娃"),
            _profile(职业="学生", 年龄段="20~25", 家庭情况="单身"),
            _profile(职业="医生", 年龄段="45~50", 家庭情况="有老人"),
        ]
        rng = random.Random(505)

        seen_high = seen_lowest = 0
        for i in range(600):
            hist = build_ota_history(profiles[i % len(profiles)], _HOME_CITY, rng)
            band = hist["常消费酒店价格带"]
            brands = set(hist["已支付品牌情况"].keys())
            if band in high_bands:
                seen_high += 1
                # High bands draw from the luxury-anchored pool.
                self.assertTrue(
                    luxury & brands,
                    f"high band {band!r} produced no luxury brand: {brands}",
                )
                self.assertFalse(
                    economy & brands,
                    f"high band {band!r} leaked economy brands: {economy & brands}",
                )
            else:
                # No non-high band should ever surface a luxury brand.
                self.assertFalse(
                    luxury & brands,
                    f"non-high band {band!r} leaked luxury brands: {luxury & brands}",
                )
            if band == lowest_band:
                seen_lowest += 1
                # Lowest band draws from the economy-anchored pool.
                self.assertTrue(
                    economy & brands,
                    f"lowest band {band!r} produced no economy brand: {brands}",
                )

        # Make sure the buckets were actually exercised.
        self.assertGreater(seen_high, 0, "no high-band samples generated")
        self.assertGreater(seen_lowest, 0, "no lowest-band samples generated")


if __name__ == "__main__":
    unittest.main()
