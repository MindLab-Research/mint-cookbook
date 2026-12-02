"""Unit tests for the bug1/bug3 synth-quality guards in task.py.

- _assert_no_target_transport_leak: reasoning tasks must not name the NEW
  target 车次/航班号 in the instruction (bug1).
- _ensure_payment_rubric: tasks with paid gold orders must carry a
  payment-status rubric so create-but-not-pay can't score reward==1 (bug3).
"""

import unittest

from vitabench_synth.domains.ota.synthesis.task import (
    _assert_no_target_transport_leak,
    _assert_no_ticket_type_leak,
    _ensure_payment_rubric,
)
from vitabench_synth.domains.ota.synthesis.blueprint import OTABlueprintSynthesisError


class TestTransportLeakGuard(unittest.TestCase):
    """Bug1: target transport number must not leak into reasoning instructions."""

    def setUp(self):
        self.env = {
            "trains": {
                "S1_T00001": {"train_number": "G3582"},
                "S1_T00002": {"train_number": "G2570"},
            },
            "flights": {"S1_F00001": {"flight_number": "HU6656"}},
        }
        # newly created target train order bound to G3582
        self.new_train_order = {
            "order_id": "OTA_46105475T003",
            "order_type": "train",
            "store_id": "S1_T00001",
            "status": "paid",
        }

    def test_reasoning_task_leaking_number_is_rejected(self):
        with self.assertRaises(OTABlueprintSynthesisError):
            _assert_no_target_transport_leak(
                instructions="去程订 G3582，返程订 G2570，都要二等座。",
                required_orders=[self.new_train_order],
                environment=self.env,
                reasoning_depth="open_lookup",
                task_id="T1",
            )

    def test_reasoning_task_without_number_passes(self):
        # conditions only, no number named -> ok
        _assert_no_target_transport_leak(
            instructions="订8月1日济南到上海的高铁，二等座，两个人。",
            required_orders=[self.new_train_order],
            environment=self.env,
            reasoning_depth="open_lookup",
            task_id="T2",
        )

    def test_non_reasoning_task_may_name_number(self):
        # user explicitly dictates the 车次 -> legitimate, not a leak
        _assert_no_target_transport_leak(
            instructions="帮我订 G3582 二等座。",
            required_orders=[self.new_train_order],
            environment=self.env,
            reasoning_depth=None,
            task_id="T3",
        )

    def test_old_order_number_is_not_a_leak(self):
        # old/owned order (S... id) carrying its number is allowed even on reasoning
        old_order = {
            "order_id": "S14275675968360087_O00001",
            "order_type": "train",
            "store_id": "S1_T00002",
            "status": "paid",
        }
        _assert_no_target_transport_leak(
            instructions="我之前订的 G2570 那班退了吧，重新查一班合适的高铁。",
            required_orders=[old_order],
            environment=self.env,
            reasoning_depth="open_lookup",
            task_id="T4",
        )

    def test_cancelled_new_order_skipped(self):
        cancelled = dict(self.new_train_order, status="cancelled")
        _assert_no_target_transport_leak(
            instructions="把 G3582 退掉。",
            required_orders=[cancelled],
            environment=self.env,
            reasoning_depth="open_lookup",
            task_id="T5",
        )


class TestPaymentRubricGuard(unittest.TestCase):
    """Bug3: paid gold orders must be covered by a payment-status rubric."""

    def test_injects_when_paid_and_no_payment_rubric(self):
        orders = [{"status": "paid"}, {"status": "paid"}]
        rubrics = ["酒店应为标准三床房", "去程席别为二等座"]
        out = _ensure_payment_rubric(orders, rubrics, "T1")
        self.assertEqual(len(out), len(rubrics) + 1)
        self.assertTrue(any("支付" in r for r in out))

    def test_no_inject_when_payment_rubric_present(self):
        orders = [{"status": "paid"}]
        rubrics = ["所有订单均应已支付"]
        out = _ensure_payment_rubric(orders, rubrics, "T2")
        self.assertEqual(out, rubrics)

    def test_no_inject_when_no_paid_order(self):
        orders = [{"status": "unpaid"}, {"status": "cancelled"}]
        rubrics = ["席别为一等座"]
        out = _ensure_payment_rubric(orders, rubrics, "T3")
        self.assertEqual(out, rubrics)

    def test_does_not_mutate_input(self):
        orders = [{"status": "paid"}]
        rubrics = ["席别为一等座"]
        _ensure_payment_rubric(orders, rubrics, "T4")
        self.assertEqual(rubrics, ["席别为一等座"])

    def test_mixed_payment_unpaid_rubric_does_not_cover_paid(self):
        # Regression: a "暂不支付" rubric (about the unpaid order) must NOT count
        # as covering the paid orders -> injection still happens.
        orders = [{"status": "paid"}, {"status": "paid"}, {"status": "unpaid"}]
        rubrics = ["景点门票包含1张成人票，且该景点订单暂不支付"]
        out = _ensure_payment_rubric(orders, rubrics, "T5")
        self.assertEqual(len(out), len(rubrics) + 1)

    def test_mixed_payment_with_paid_assertion_not_injected(self):
        # A rubric that asserts paid AND unpaid in one line covers the paid orders.
        orders = [{"status": "paid"}, {"status": "paid"}, {"status": "unpaid"}]
        rubrics = ["机票与酒店订单状态为已支付，景点订单状态为未支付"]
        out = _ensure_payment_rubric(orders, rubrics, "T6")
        self.assertEqual(out, rubrics)


class TestTicketTypeLeakGuard(unittest.TestCase):
    """Bug1: ticket-inference tasks must not spell out the resolved 票型."""

    def test_inference_axis_leaking_ticket_type_is_rejected(self):
        for axis in ("age_implicit", "role_implicit", "avoid_stranger"):
            with self.assertRaises(OTABlueprintSynthesisError):
                _assert_no_ticket_type_leak(
                    instructions="买三张票，我一张成人票，我妈一张老年票，孩子一张儿童票。",
                    traveler_axis=axis,
                    task_id="T1",
                )

    def test_inference_axis_without_ticket_type_passes(self):
        _assert_no_ticket_type_leak(
            instructions="我和我妈（65岁）、女儿（8岁）三个人，你看票怎么买合适。",
            traveler_axis="age_implicit",
            task_id="T2",
        )

    def test_explicit_axis_may_name_ticket_type(self):
        # user dictated ticket types -> legitimate even with ticket words present
        _assert_no_ticket_type_leak(
            instructions="买两张成人票、一张儿童票。",
            traveler_axis="explicit_ticket_types",
            task_id="T3",
        )


if __name__ == "__main__":
    unittest.main()
