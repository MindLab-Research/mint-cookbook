"""Focused contract tests for gpqa_diamond_grpo.

These are credential-free: they pin the data shape, the prompt/scorer contract,
and the arithmetic that the live smoke suite depends on. Run with:

    uv run python -m unittest tests.test_train
"""

from __future__ import annotations

import csv
import json
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT_DIR))

import train  # noqa: E402


class TestData(unittest.TestCase):
    def test_full_split_has_198_rows(self) -> None:
        rows = train.load_rows(
            EXPERIMENT_DIR / "data" / "train" / "full.csv", expect_full=True
        )
        self.assertEqual(len(rows), 198)

    def test_smoke_split_has_8_rows(self) -> None:
        rows = train.load_rows(
            EXPERIMENT_DIR / "data" / "train" / "smoke.csv", expect_full=False
        )
        self.assertEqual(len(rows), 8)

    def test_train_and_eval_full_split_are_identical(self) -> None:
        # Train-on-test is intentional; keep the two manifests byte-identical
        # so a future accidental divergence shows up as a test failure.
        train_bytes = (EXPERIMENT_DIR / "data" / "train" / "full.csv").read_bytes()
        eval_bytes = (EXPERIMENT_DIR / "data" / "eval" / "full.csv").read_bytes()
        self.assertEqual(train_bytes, eval_bytes)

    def test_required_columns_present(self) -> None:
        with (EXPERIMENT_DIR / "data" / "train" / "full.csv").open(
            newline="", encoding="utf-8"
        ) as handle:
            reader = csv.DictReader(handle)
            self.assertTrue(
                set(train.REQUIRED_CSV_COLUMNS).issubset(set(reader.fieldnames or []))
            )


class TestSplitExpectations(unittest.TestCase):
    """`expect_full` is derived from the split name, not hard-coded per call."""

    def test_full_split_is_validated(self) -> None:
        self.assertTrue(train.expects_full_split("data/eval/full.csv"))
        self.assertTrue(train.expects_full_split(EXPERIMENT_DIR / "data" / "train" / "full.csv"))

    def test_smoke_split_is_not_validated(self) -> None:
        # Regression guard: passing the 8-row smoke split to --eval-data used to
        # abort with "GPQA-Diamond requires 198 rows, got 8".
        self.assertFalse(train.expects_full_split("data/eval/smoke.csv"))


class TestPromptAndScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = train.load_rows(
            EXPERIMENT_DIR / "data" / "train" / "smoke.csv", expect_full=False
        )
        self.row = self.rows[0]

    def test_option_order_is_randomized(self) -> None:
        prompts = {train.format_question_with_answer(self.row)[0] for _ in range(32)}
        self.assertGreater(len(prompts), 1)

    def test_gold_letter_points_at_the_correct_answer(self) -> None:
        for _ in range(32):
            prompt, gold = train.format_question_with_answer(self.row)
            options = dict(re.findall(r"(?m)^([A-D])\) (.+)$", prompt))
            self.assertEqual(options[gold], self.row["answer"]["correct_answer"])

    def test_prompt_matches_simple_evals_shape(self) -> None:
        prompt, _ = train.format_question_with_answer(self.row)
        self.assertIn("The last line of your response should be of the following format", prompt)
        self.assertIn("A) ", prompt)
        self.assertIn("D) ", prompt)
        self.assertIn(self.row["question"], prompt)

    def test_parser_takes_the_last_answer_line(self) -> None:
        text = "draft\nAnswer: A\nmore reasoning\nAnswer: C"
        self.assertEqual(train.extract_answer(text), "C")

    def test_parser_is_case_insensitive_and_optional_dollar_signs(self) -> None:
        for text in ("answer: b", "Answer:$B$", "Answer:\tD"):
            self.assertIn(train.extract_answer(text), {"A", "B", "C", "D"})

    def test_parser_returns_none_without_an_answer(self) -> None:
        self.assertIsNone(train.extract_answer("no verdict here"))

    def test_scorer_is_exact_match(self) -> None:
        self.assertEqual(train.score_response("A", "A"), 1.0)
        self.assertEqual(train.score_response("B", "A"), 0.0)
        self.assertEqual(train.score_response(None, "A"), 0.0)


class TestPromptTokens(unittest.TestCase):
    """apply_chat_template's return shape differs across transformers versions."""

    class _BatchEncodingLike(dict):
        @property
        def input_ids(self):
            return self["input_ids"]

    def test_batch_encoding_return_is_unwrapped(self) -> None:
        # Regression guard: iterating the mapping yields its KEYS, which reaches
        # the sampler as garbage token ids ([int('input_ids'), ...] raising).
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return TestPromptTokens._BatchEncodingLike(
                    {"input_ids": [7, 8, 9], "attention_mask": [1, 1, 1]}
                )

        self.assertEqual(train.build_prompt_tokens(Tokenizer(), []), [7, 8, 9])

    def test_plain_list_return_is_passed_through(self) -> None:
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [1, 2, 3]

        self.assertEqual(train.build_prompt_tokens(Tokenizer(), []), [1, 2, 3])

    def test_nested_list_return_is_flattened(self) -> None:
        class Tokenizer:
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                return [[4, 5]]

        self.assertEqual(train.build_prompt_tokens(Tokenizer(), []), [4, 5])


class TestGroupArithmetic(unittest.TestCase):
    def test_rollout_rng_is_stable_for_one_key(self) -> None:
        # Same key -> same stream, so a re-run reproduces the same prompt.
        first = train.rollout_rng(42, 3, 7).sample(["a", "b", "c", "d"], 4)
        second = train.rollout_rng(42, 3, 7).sample(["a", "b", "c", "d"], 4)
        self.assertEqual(first, second)

    def test_group_members_share_one_option_order(self) -> None:
        # Regression guard: the loop used to draw the option order per sample,
        # which gave the members of a group different gold letters.
        rows = train.load_rows(
            EXPERIMENT_DIR / "data" / "train" / "smoke.csv", expect_full=False
        )
        row = rows[0]
        seen = {
            train.format_question_with_answer(row, rng=train.rollout_rng(42, 1, 1))
            for _ in range(4)
        }
        self.assertEqual(len(seen), 1, "group members must see one option order")

    def test_distinct_keys_give_distinct_orders(self) -> None:
        rows = train.load_rows(
            EXPERIMENT_DIR / "data" / "train" / "smoke.csv", expect_full=False
        )
        prompts = {
            train.rollout_rng(42, row["id"]).sample(["a", "b", "c", "d"], 4)[0]
            for row in rows
        }
        # A single shared seed put the same option first for every row.
        self.assertGreater(len(prompts), 1)

    def test_advantages_are_zero_when_all_rewards_equal(self) -> None:
        # The Gate-008 observation: a flat group carries no learning signal.
        advantages = train.group_advantages([1.0, 1.0, 1.0, 1.0])
        self.assertEqual(advantages, [0.0, 0.0, 0.0, 0.0])

    def test_advantages_are_standardized(self) -> None:
        advantages = train.group_advantages([0.0, 1.0, 0.0, 1.0])
        self.assertAlmostEqual(sum(advantages), 0.0, places=5)
        self.assertGreater(advantages[1], 0.0)
        self.assertLess(advantages[0], 0.0)

    def test_raw_advantages_skip_std_normalization(self) -> None:
        # Dr.GRPO (PR #3): within-group deviation only.
        advantages = train.group_advantages([0.0, 1.0, 0.0, 1.0], mode="raw")
        self.assertEqual(advantages, [-0.5, 0.5, -0.5, 0.5])

    def test_raw_and_std_share_zero_for_flat_groups(self) -> None:
        for mode in ("std", "raw"):
            advantages = train.group_advantages([1.0, 1.0], mode=mode)
            self.assertEqual(advantages, [0.0, 0.0])

    def test_cyclic_selection_covers_every_row(self) -> None:
        rows = [{"id": i} for i in range(10)]
        seen: set[int] = set()
        for step in range(1, 6):
            for row in train.select_cyclic_rows(rows, step, 2):
                seen.add(row["id"])
        self.assertEqual(len(seen), 10)

    def test_cyclic_selection_has_no_duplicates_inside_a_step(self) -> None:
        rows = [{"id": i} for i in range(10)]
        picked = train.select_cyclic_rows(rows, step=1, count=4)
        self.assertEqual(len({row["id"] for row in picked}), 4)


class TestCLI(unittest.TestCase):
    def test_group_size_must_be_at_least_two(self) -> None:
        with self.assertRaises(SystemExit):
            train.parse_args(["--group-size", "1"])

    def test_group_size_default_matches_the_recipe(self) -> None:
        args = train.parse_args([])
        self.assertEqual(args.groups_per_batch, 64)
        self.assertEqual(args.group_size, 16)
        self.assertEqual(args.grpo_steps, 20)
        self.assertEqual(args.rl_learning_rate, 1e-5)

    def test_ppo_epochs_must_be_at_least_one(self) -> None:
        with self.assertRaises(SystemExit):
            train.parse_args(["--ppo-epochs", "0"])

    def test_ppo_clip_eps_must_be_inside_the_unit_interval(self) -> None:
        with self.assertRaises(SystemExit):
            train.parse_args(["--ppo-clip-eps", "1.5"])
        with self.assertRaises(SystemExit):
            train.parse_args(["--ppo-clip-eps-high", "0.0"])

    def test_ppo_loss_config_uses_the_threshold_aliases(self) -> None:
        args = train.parse_args(
            ["--rl-loss", "ppo", "--ppo-clip-eps", "0.2", "--ppo-clip-eps-high", "0.28"]
        )
        config = train.ppo_loss_config(args)
        # PR #3 DAPO clip-higher: lower stays 1-eps, upper is 1+eps_high.
        self.assertEqual(config["clip_low_threshold"], 0.8)
        self.assertEqual(config["clip_high_threshold"], 1.28)


class TestForwardBackwardEpochs(unittest.IsolatedAsyncioTestCase):
    class _Obj:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _FakeTrainingClient:
        def __init__(self, losses: list[float], grads: list[float]):
            self.losses = losses
            self.grads = grads
            self.fb_calls: list[tuple[int, str, dict[str, float]]] = []
            self.optim_calls: list[float] = []

        async def forward_backward_async(
            self, datums, loss_fn=None, loss_fn_config=None
        ):
            self.fb_calls.append(
                (len(datums), loss_fn, dict(loss_fn_config or {}))
            )
            loss = self.losses[min(len(self.fb_calls) - 1, len(self.losses) - 1)]
            return TestForwardBackwardEpochs._Obj(
                metrics={"loss:mean": loss, "ratio:mean": 1.0, "clipfrac_mean": 0.5}
            )

        async def optim_step_async(self, params):
            self.optim_calls.append(params.grad_clip_norm)
            grad = self.grads[min(len(self.optim_calls) - 1, len(self.grads) - 1)]
            return TestForwardBackwardEpochs._Obj(metrics={"grad_norm": grad})

    class _FlakyTrainingClient(_FakeTrainingClient):
        """Fails the first N forward_backward calls with a composer-loss error."""

        def __init__(self, losses, grads, fb_failures=1):
            super().__init__(losses, grads)
            self.fb_failures = fb_failures

        async def forward_backward_async(
            self, datums, loss_fn=None, loss_fn_config=None
        ):
            self.fb_calls.append(
                (len(datums), loss_fn, dict(loss_fn_config or {}))
            )
            if len(self.fb_calls) <= self.fb_failures:
                raise ConnectionError("composer instance lost connection")
            loss = self.losses[0]
            return TestForwardBackwardEpochs._Obj(
                metrics={"loss:mean": loss, "ratio:mean": 1.0, "clipfrac_mean": 0.5}
            )

    def test_fb_failure_without_rebuild_propagates_immediately(self) -> None:
        # Regression: blind FB re-sends double-count gradients (mlite
        # accumulates in the session buffer). Without a rebuild callback the
        # failure must propagate — never a blind retry.
        import asyncio

        client = self._FlakyTrainingClient(
            losses=[1.0], grads=[10.0], fb_failures=1
        )
        with self.assertRaises(ConnectionError):
            asyncio.run(
                train.forward_backward_epochs(
                    client,
                    datums=["d1"],
                    loss_fn="ppo",
                    loss_fn_config={"clip_low_threshold": 0.8},
                    learning_rate=1e-5,
                    grad_clip_norm=0.0,
                    epochs=1,
                    max_retries=2,
                    retry_base_delay=0.0,
                    rebuild_client=None,
                )
            )
        self.assertEqual(len(client.fb_calls), 1, "no blind re-send")

    def test_fb_recovers_via_checkpoint_rebuild(self) -> None:
        import asyncio

        client = self._FlakyTrainingClient(
            losses=[1.0], grads=[10.0], fb_failures=1
        )
        rebuilt = self._FakeTrainingClient(losses=[1.0], grads=[10.0])
        rebuilds = []

        async def rebuild():
            rebuilds.append(True)
            return rebuilt

        fb, opt, returned_client, detail = asyncio.run(
            train.forward_backward_epochs(
                client,
                datums=["d1"],
                loss_fn="ppo",
                loss_fn_config={"clip_low_threshold": 0.8},
                learning_rate=1e-5,
                grad_clip_norm=0.0,
                epochs=1,
                max_retries=2,
                retry_base_delay=0.0,
                rebuild_client=rebuild,
            )
        )
        self.assertEqual(len(rebuilds), 1)
        self.assertEqual(len(client.fb_calls), 1, "old client never re-sent")
        self.assertEqual(len(rebuilt.fb_calls), 1, "re-sent to the rebuilt client")
        self.assertIs(returned_client, rebuilt, "caller gets the rebuilt client")
        self.assertEqual(fb.metrics["loss:mean"], 1.0)
        self.assertEqual(len(detail), 1)

    def test_fb_retry_exhaustion_raises_after_rebuilds(self) -> None:
        import asyncio

        client = self._FlakyTrainingClient(
            losses=[1.0], grads=[10.0], fb_failures=99
        )
        rebuilds = []

        async def rebuild():
            rebuilds.append(True)
            return self._FlakyTrainingClient(
                losses=[1.0], grads=[10.0], fb_failures=99
            )

        with self.assertRaises(ConnectionError):
            asyncio.run(
                train.forward_backward_epochs(
                    client,
                    datums=["d1"],
                    loss_fn="ppo",
                    loss_fn_config={"clip_low_threshold": 0.8},
                    learning_rate=1e-5,
                    grad_clip_norm=0.0,
                    epochs=1,
                    max_retries=2,
                    retry_base_delay=0.0,
                    rebuild_client=rebuild,
                )
            )
        self.assertEqual(len(rebuilds), 2, "one rebuild per retry")

    def test_two_epochs_run_two_full_batch_updates(self) -> None:
        import asyncio

        client = self._FakeTrainingClient(losses=[1.0, 2.0], grads=[10.0, 20.0])
        args = train.parse_args(
            ["--rl-loss", "ppo", "--ppo-epochs", "2", "--grad-clip-norm", "1.0"]
        )
        fb, opt, returned_client, detail = asyncio.run(
            train.forward_backward_epochs(
                client,
                datums=["d1", "d2"],
                loss_fn="ppo",
                loss_fn_config=train.ppo_loss_config(args),
                learning_rate=1e-5,
                grad_clip_norm=1.0,
                epochs=2,
            )
        )
        self.assertIs(returned_client, client, "no rebuild on the happy path")
        self.assertEqual(len(client.fb_calls), 2)
        self.assertEqual(client.fb_calls[0][0], 2, "full batch both epochs")
        self.assertEqual(client.fb_calls[0][1], "ppo")
        self.assertEqual(client.fb_calls[0][2]["clip_low_threshold"], 0.8)
        self.assertEqual(client.fb_calls[0][2]["clip_high_threshold"], 1.28)
        self.assertEqual(client.optim_calls, [1.0, 1.0])
        self.assertEqual([d["loss"] for d in detail], [1.0, 2.0])
        self.assertEqual([d["grad_norm"] for d in detail], [10.0, 20.0])
        self.assertEqual(fb.metrics["loss:mean"], 2.0)
        self.assertEqual(opt.metrics["grad_norm"], 20.0)

    def test_non_finite_gradient_aborts_before_commit(self) -> None:
        import asyncio

        client = self._FakeTrainingClient(losses=[1.0], grads=[float("nan")])
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            asyncio.run(
                train.forward_backward_epochs(
                    client,
                    datums=["d1"],
                    loss_fn="ppo",
                    loss_fn_config={"clip_low_threshold": 0.8},
                    learning_rate=1e-5,
                    grad_clip_norm=0.0,
                    epochs=1,
                )
            )
        self.assertEqual(len(client.fb_calls), 1)
        self.assertEqual(len(client.optim_calls), 1, "the guard fires after optim_step")

    def test_importance_sampling_runs_one_epoch_without_config(self) -> None:
        import asyncio

        client = self._FakeTrainingClient(losses=[0.5], grads=[7.0])
        fb, opt, returned_client, detail = asyncio.run(
            train.forward_backward_epochs(
                client,
                datums=["d1"],
                loss_fn="importance_sampling",
                loss_fn_config=None,
                learning_rate=1e-5,
                grad_clip_norm=0.0,
                epochs=1,
            )
        )
        self.assertIs(returned_client, client)
        self.assertEqual(client.fb_calls, [(1, "importance_sampling", {})])
        self.assertEqual(len(detail), 1)


    def test_default_saves_state_every_step(self) -> None:
        args = train.parse_args([])
        self.assertEqual(args.save_state_every_steps, 1)

    def test_resume_flag_is_off_by_default(self) -> None:
        self.assertFalse(train.parse_args([]).resume)

    def test_sample_retry_defaults(self) -> None:
        args = train.parse_args([])
        self.assertEqual(args.sample_max_retries, 3)
        self.assertEqual(args.sample_retry_base_delay, 10.0)

    def test_sample_retry_values_are_validated(self) -> None:
        with self.assertRaises(SystemExit):
            train.parse_args(["--sample-max-retries", "-1"])
        with self.assertRaises(SystemExit):
            train.parse_args(["--sample-retry-base-delay", "-1"])


class TestSampleRetry(unittest.IsolatedAsyncioTestCase):
    async def test_first_attempt_success_does_not_retry(self) -> None:
        import asyncio

        calls = 0

        async def flaky() -> str:
            nonlocal calls
            calls += 1
            return "ok"

        result = await train.retry_async_call(
            flaky, max_retries=3, base_delay=0.0, label="sample"
        )
        self.assertEqual(result, "ok")
        self.assertEqual(calls, 1)

    async def test_recovers_after_transient_failures(self) -> None:
        import asyncio

        calls = 0

        async def flaky() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise ConnectionError("composer instance lost connection")
            return "recovered"

        result = await train.retry_async_call(
            flaky, max_retries=3, base_delay=0.0, label="sample"
        )
        self.assertEqual(result, "recovered")
        self.assertEqual(calls, 3)

    async def test_exhausts_retries_and_raises(self) -> None:
        import asyncio

        calls = 0

        async def always_fails() -> str:
            nonlocal calls
            calls += 1
            raise ConnectionError("still down")

        with self.assertRaises(ConnectionError):
            await train.retry_async_call(
                always_fails, max_retries=2, base_delay=0.0, label="sample"
            )
        self.assertEqual(calls, 3, "initial attempt + 2 retries")

    async def test_zero_retries_means_single_attempt(self) -> None:
        import asyncio

        calls = 0

        async def always_fails() -> str:
            nonlocal calls
            calls += 1
            raise ConnectionError("down")

        with self.assertRaises(ConnectionError):
            await train.retry_async_call(
                always_fails, max_retries=0, base_delay=0.0, label="sample"
            )
        self.assertEqual(calls, 1)


class TestResumeHelpers(unittest.TestCase):
    def test_read_last_checkpoint_returns_none_when_absent_or_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "checkpoints.jsonl"
            self.assertIsNone(train.read_last_checkpoint(path))
            path.write_text("")
            self.assertIsNone(train.read_last_checkpoint(path))

    def test_read_last_checkpoint_takes_the_latest_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "checkpoints.jsonl"
            path.write_text(
                '{"step": 1, "next_step": 2, "state_path": "tinker://a"}\n'
                '{"step": 2, "next_step": 3, "state_path": "tinker://b"}\n'
            )
            last = train.read_last_checkpoint(path)
            self.assertEqual(last["state_path"], "tinker://b")
            self.assertEqual(last["next_step"], 3)

    def test_trim_run_artifacts_drops_uncommitted_steps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (run / "train").mkdir()
            (run / "eval").mkdir()
            (run / "train" / "metrics.jsonl").write_text(
                '{"step": 1, "loss": 0.1}\n'
                '{"step": 2, "loss": 0.2}\n'
                '{"step": 3, "loss": 0.3}\n'
            )
            (run / "train" / "rollouts.jsonl").write_text(
                '{"step": 3}\n{"step": 2}\n'
            )
            (run / "eval" / "periodic.jsonl").write_text(
                '{"step": 4, "accuracy": 0.9}\n'
            )
            removed = train.trim_run_artifacts(run, next_step=3)
            # metrics step-3, rollouts step-3, periodic step-4 removed
            self.assertEqual(removed, 3)
            metrics = [
                json.loads(line)["step"]
                for line in (run / "train" / "metrics.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(metrics, [1, 2])
            rollouts = [
                json.loads(line)["step"]
                for line in (run / "train" / "rollouts.jsonl")
                .read_text()
                .splitlines()
            ]
            self.assertEqual(rollouts, [2])
            self.assertEqual(
                (run / "eval" / "periodic.jsonl").read_text(), ""
            )

    def test_trim_run_artifacts_tolerates_string_steps(self) -> None:
        # Older runs serialised "step" as a string; int() must still compare.
        with tempfile.TemporaryDirectory() as td:
            run = Path(td)
            (run / "train").mkdir()
            (run / "eval").mkdir()
            (run / "train" / "metrics.jsonl").write_text('{"step": "2"}\n')
            removed = train.trim_run_artifacts(run, next_step=2)
            self.assertEqual(removed, 1)
            self.assertEqual((run / "train" / "metrics.jsonl").read_text(), "")


class TestDryRun(unittest.TestCase):
    def test_dry_run_check_passes_on_the_real_data(self) -> None:
        rows = train.load_rows(
            EXPERIMENT_DIR / "data" / "train" / "full.csv", expect_full=True
        )
        self.assertTrue(train.dry_run_check(rows))


if __name__ == "__main__":
    unittest.main()
