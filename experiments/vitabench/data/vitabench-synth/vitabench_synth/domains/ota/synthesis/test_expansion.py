"""Unit tests for _expand_to_full_orders function.

Tests the expansion of LLM intent representation to official 14-field orders
with multi-row products for hotel, flight, train, and attraction types.
"""

import random
import unittest

from vitabench_synth.domains.ota.synthesis.task import _expand_to_full_orders


class TestOrderExpansion(unittest.TestCase):
    """Test suite for order expansion logic."""

    def setUp(self):
        """Set up common test fixtures."""
        self.rng = random.Random(42)
        self.task_id = "TEST_00000001"
        self.user_id = "U123456"

        # Mock environment based on reference vitabench data structure
        self.environment = {
            "time": "2026-08-01 10:00:00",
            "user_id": self.user_id,
            "hotels": {
                "H00001": {
                    "hotel_id": "H00001",
                    "hotel_name": "测试酒店",
                    "score": 4.5,
                    "star_rating": 4,
                    "location": {
                        "address": "测试地址123号",
                        "latitude": 39.9042,
                        "longitude": 116.4074
                    },
                    "hotel_type": "target",
                    "products": [
                        # 2026-08-01 products
                        {
                            "product_id": "H00001_P00001",
                            "price": 680,
                            "quantity": 5,
                            "date": "2026-08-01",
                            "product_type": "target",
                            "room_type": "豪华大床房"
                        },
                        {
                            "product_id": "H00001_P00002",
                            "price": 620,
                            "quantity": 5,
                            "date": "2026-08-01",
                            "product_type": "target",
                            "room_type": "舒适双床房"
                        },
                        # 2026-08-02 products
                        {
                            "product_id": "H00001_P00003",
                            "price": 680,
                            "quantity": 5,
                            "date": "2026-08-02",
                            "product_type": "target",
                            "room_type": "豪华大床房"
                        },
                        {
                            "product_id": "H00001_P00004",
                            "price": 620,
                            "quantity": 5,
                            "date": "2026-08-02",
                            "product_type": "target",
                            "room_type": "舒适双床房"
                        },
                        # 2026-08-03 products
                        {
                            "product_id": "H00001_P00005",
                            "price": 680,
                            "quantity": 5,
                            "date": "2026-08-03",
                            "product_type": "target",
                            "room_type": "豪华大床房"
                        },
                        {
                            "product_id": "H00001_P00006",
                            "price": 620,
                            "quantity": 5,
                            "date": "2026-08-03",
                            "product_type": "target",
                            "room_type": "舒适双床房"
                        },
                    ]
                }
            },
            "flights": {
                "F00001": {
                    "flight_id": "F00001",
                    "flight_number": "MU5438",
                    "departure_city": "北京",
                    "arrival_city": "上海",
                    "departure_time": "08:30",
                    "arrival_time": "10:15",
                    "flight_type": "target",
                    "products": [
                        {
                            "product_id": "F00001_P00001",
                            "price": 650,
                            "quantity": 50,
                            "date": "2026-08-01",
                            "product_type": "target",
                            "seat_type": "经济舱"
                        },
                        {
                            "product_id": "F00001_P00002",
                            "price": 1480,
                            "quantity": 10,
                            "date": "2026-08-01",
                            "product_type": "target",
                            "seat_type": "商务舱"
                        },
                    ]
                }
            },
            "trains": {
                "T00001": {
                    "train_id": "T00001",
                    "train_number": "G1834",
                    "departure_city": "北京",
                    "arrival_city": "上海",
                    "departure_time": "07:42",
                    "arrival_time": "12:28",
                    "train_type": "target",
                    "products": [
                        {
                            "product_id": "T00001_P00001",
                            "price": 553,
                            "quantity": 200,
                            "date": "2026-08-01",
                            "product_type": "target",
                            "seat_type": "二等座"
                        },
                        {
                            "product_id": "T00001_P00002",
                            "price": 885,
                            "quantity": 50,
                            "date": "2026-08-01",
                            "product_type": "target",
                            "seat_type": "一等座"
                        },
                    ]
                }
            },
            "attractions": {
                "A00001": {
                    "attraction_id": "A00001",
                    "attraction_name": "测试景点",
                    "location": {
                        "address": "测试景点地址",
                        "latitude": 39.9042,
                        "longitude": 116.4074
                    },
                    "attraction_type": "target",
                    "ticket_price": 60,
                    "products": [
                        # 2026-08-01 products
                        {
                            "product_id": "A00001_P00001",
                            "price": 60,
                            "quantity": 1000,
                            "date": "2026-08-01",
                            "product_type": "target",
                            "ticket_type": "成人票"
                        },
                        {
                            "product_id": "A00001_P00002",
                            "price": 30,
                            "quantity": 500,
                            "date": "2026-08-01",
                            "product_type": "target",
                            "ticket_type": "儿童票"
                        },
                        # 2026-08-02 products
                        {
                            "product_id": "A00001_P00003",
                            "price": 60,
                            "quantity": 1000,
                            "date": "2026-08-02",
                            "product_type": "target",
                            "ticket_type": "成人票"
                        },
                        {
                            "product_id": "A00001_P00004",
                            "price": 30,
                            "quantity": 500,
                            "date": "2026-08-02",
                            "product_type": "target",
                            "ticket_type": "儿童票"
                        },
                    ]
                }
            },
        }

    def test_expand_hotel_3_nights_2_room_types(self):
        """Test hotel expansion: 3 nights × 2 room types = 6 product rows."""
        intents = [{
            "type": "hotel",
            "hotel_id": "H00001",
            "action": "create",
            "status": "paid",
            "details": {
                "check_in": "2026-08-01",
                "check_out": "2026-08-04",  # 3 nights: 08-01, 08-02, 08-03
                "room_types": ["豪华大床房", "舒适双床房"],
                "quantity": 1
            }
        }]

        orders = _expand_to_full_orders(
            intents, self.environment, self.task_id, self.user_id, self.rng
        )

        # Verify order structure
        self.assertEqual(len(orders), 1, "Should generate exactly 1 order")
        order = orders[0]

        # Verify order metadata
        self.assertEqual(order["order_id"], f"{self.task_id}T001")
        self.assertEqual(order["order_type"], "hotel")
        self.assertEqual(order["user_id"], self.user_id)
        self.assertEqual(order["store_id"], "H00001")
        self.assertEqual(order["status"], "paid")

        # Verify products: 3 nights × 2 room types = 6 rows
        products = order["products"]
        self.assertEqual(len(products), 6, "Should have 6 product rows (3 nights × 2 room types)")

        # Verify product structure and dates
        expected_dates = ["2026-08-01", "2026-08-02", "2026-08-03"]
        expected_room_types = ["豪华大床房", "舒适双床房"]

        date_room_combinations = [(p["date"], p["room_type"]) for p in products]
        expected_combinations = [
            (date, room_type)
            for date in expected_dates
            for room_type in expected_room_types
        ]
        self.assertEqual(
            sorted(date_room_combinations),
            sorted(expected_combinations),
            "Products should cover all date × room_type combinations"
        )

        # Verify all product_ids exist in environment
        hotel = self.environment["hotels"]["H00001"]
        env_product_ids = {p["product_id"] for p in hotel["products"]}
        for p in products:
            self.assertIn(
                p["product_id"],
                env_product_ids,
                f"Product ID {p['product_id']} should exist in environment"
            )
            self.assertEqual(p["quantity"], 1, "Each product quantity should be 1")
            self.assertIn("price", p, "Each product should have a price")
            self.assertIn("date", p, "Each product should have a date")
            self.assertIn("room_type", p, "Each product should have a room_type")

        # Verify total_price calculation
        expected_total = sum(p["price"] * p["quantity"] for p in products)
        self.assertEqual(
            order["total_price"],
            expected_total,
            "total_price should equal sum(price × quantity)"
        )

        # Expected: (680+620) * 3 nights * 1 quantity = 3900
        self.assertEqual(order["total_price"], 3900)

    def test_expand_flight_one_way(self):
        """Test flight expansion: 1 departure date = 1 product row."""
        intents = [{
            "type": "flight",
            "flight_id": "F00001",
            "action": "create",
            "status": "paid",
            "details": {
                "departure_date": "2026-08-01",
                "seat_type": "经济舱",
                "quantity": 2
            }
        }]

        orders = _expand_to_full_orders(
            intents, self.environment, self.task_id, self.user_id, self.rng
        )

        # Verify order structure
        self.assertEqual(len(orders), 1, "Should generate exactly 1 order")
        order = orders[0]

        # Verify order metadata
        self.assertEqual(order["order_id"], f"{self.task_id}T001")
        self.assertEqual(order["order_type"], "flight")
        self.assertEqual(order["user_id"], self.user_id)
        self.assertEqual(order["store_id"], "F00001")
        self.assertEqual(order["status"], "paid")
        self.assertIsNone(order["location"], "Flight orders should have null location")

        # Verify products: 1 row for single flight
        products = order["products"]
        self.assertEqual(len(products), 1, "Should have exactly 1 product row")

        product = products[0]
        self.assertEqual(product["date"], "2026-08-01")
        self.assertEqual(product["seat_type"], "经济舱")
        self.assertEqual(product["quantity"], 2)
        self.assertEqual(product["price"], 650)

        # Verify product_id exists in environment
        flight = self.environment["flights"]["F00001"]
        env_product_ids = {p["product_id"] for p in flight["products"]}
        self.assertIn(
            product["product_id"],
            env_product_ids,
            f"Product ID {product['product_id']} should exist in environment"
        )

        # Verify total_price: price × quantity
        expected_total = product["price"] * product["quantity"]
        self.assertEqual(
            order["total_price"],
            expected_total,
            "total_price should equal price × quantity"
        )
        self.assertEqual(order["total_price"], 1300)  # 650 × 2

    def test_expand_train_one_way(self):
        """Test train expansion: 1 departure date = 1 product row."""
        intents = [{
            "type": "train",
            "train_id": "T00001",
            "action": "create",
            "status": "paid",
            "details": {
                "departure_date": "2026-08-01",
                "seat_type": "二等座",
                "quantity": 3
            }
        }]

        orders = _expand_to_full_orders(
            intents, self.environment, self.task_id, self.user_id, self.rng
        )

        # Verify order structure
        self.assertEqual(len(orders), 1, "Should generate exactly 1 order")
        order = orders[0]

        # Verify order metadata
        self.assertEqual(order["order_id"], f"{self.task_id}T001")
        self.assertEqual(order["order_type"], "train")
        self.assertEqual(order["user_id"], self.user_id)
        self.assertEqual(order["store_id"], "T00001")
        self.assertEqual(order["status"], "paid")
        self.assertIsNone(order["location"], "Train orders should have null location")

        # Verify products: 1 row for single train
        products = order["products"]
        self.assertEqual(len(products), 1, "Should have exactly 1 product row")

        product = products[0]
        self.assertEqual(product["date"], "2026-08-01")
        self.assertEqual(product["seat_type"], "二等座")
        self.assertEqual(product["quantity"], 3)
        self.assertEqual(product["price"], 553)

        # Verify product_id exists in environment
        train = self.environment["trains"]["T00001"]
        env_product_ids = {p["product_id"] for p in train["products"]}
        self.assertIn(
            product["product_id"],
            env_product_ids,
            f"Product ID {product['product_id']} should exist in environment"
        )

        # Verify total_price: price × quantity
        expected_total = product["price"] * product["quantity"]
        self.assertEqual(
            order["total_price"],
            expected_total,
            "total_price should equal price × quantity"
        )
        self.assertEqual(order["total_price"], 1659)  # 553 × 3

    def test_expand_attraction_2_dates_2_ticket_types(self):
        """Test attraction expansion: 2 dates × 2 ticket types = 4 product rows."""
        intents = [{
            "type": "attraction",
            "attraction_id": "A00001",
            "action": "create",
            "status": "paid",
            "details": {
                "visit_dates": ["2026-08-01", "2026-08-02"],
                "ticket_types": ["成人票", "儿童票"],
                "quantity": 2
            }
        }]

        orders = _expand_to_full_orders(
            intents, self.environment, self.task_id, self.user_id, self.rng
        )

        # Verify order structure
        self.assertEqual(len(orders), 1, "Should generate exactly 1 order")
        order = orders[0]

        # Verify order metadata
        self.assertEqual(order["order_id"], f"{self.task_id}T001")
        self.assertEqual(order["order_type"], "attraction")
        self.assertEqual(order["user_id"], self.user_id)
        self.assertEqual(order["store_id"], "A00001")
        self.assertEqual(order["status"], "paid")
        self.assertIsNone(order["location"], "Attraction orders should have null location")

        # Verify products: 2 dates × 2 ticket types = 4 rows
        products = order["products"]
        self.assertEqual(len(products), 4, "Should have 4 product rows (2 dates × 2 ticket types)")

        # Verify product structure and combinations
        expected_dates = ["2026-08-01", "2026-08-02"]
        expected_ticket_types = ["成人票", "儿童票"]

        date_ticket_combinations = [(p["date"], p["ticket_type"]) for p in products]
        expected_combinations = [
            (date, ticket_type)
            for date in expected_dates
            for ticket_type in expected_ticket_types
        ]
        self.assertEqual(
            sorted(date_ticket_combinations),
            sorted(expected_combinations),
            "Products should cover all date × ticket_type combinations"
        )

        # Verify all product_ids exist in environment
        attraction = self.environment["attractions"]["A00001"]
        env_product_ids = {p["product_id"] for p in attraction["products"]}
        for p in products:
            self.assertIn(
                p["product_id"],
                env_product_ids,
                f"Product ID {p['product_id']} should exist in environment"
            )
            self.assertEqual(p["quantity"], 2, "Each product quantity should be 2")
            self.assertIn("price", p, "Each product should have a price")
            self.assertIn("date", p, "Each product should have a date")
            self.assertIn("ticket_type", p, "Each product should have a ticket_type")

        # Verify total_price calculation
        expected_total = sum(p["price"] * p["quantity"] for p in products)
        self.assertEqual(
            order["total_price"],
            expected_total,
            "total_price should equal sum(price × quantity)"
        )

        # Expected: 2 dates × [(60×2 for 成人票) + (30×2 for 儿童票)] = 360
        self.assertEqual(order["total_price"], 360)


if __name__ == "__main__":
    unittest.main()
