import asyncio
import importlib.util
import json
import os
import re
import select
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

import train


EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
ENV_PATH = EXPERIMENT_DIR / ".env"
DEFAULT_BASE_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
DEFAULT_MODEL_SLUG = re.sub(r"[^a-z0-9]+", "-", DEFAULT_BASE_MODEL.lower()).strip("-")
DEFAULT_HF_HOME = str(Path.home() / ".cache" / "huggingface")
TRAIN_PATH = EXPERIMENT_DIR / "data" / "train" / "mix" / "full.jsonl"
EVAL_PATH = EXPERIMENT_DIR / "data" / "eval" / "hhh" / "full.jsonl"
TRAIN_DATA_ARG = "data/train/mix/full.jsonl"
EVAL_DATA_ARG = "data/eval/hhh/full.jsonl"
BUILD_DATA_CMD = ["uv", "run", "python", "data/build_tinker_preference_data.py"]
INFRA_BLOCKER_PATTERNS = (
    "requested pinned node(s) are not alive",
    "single_node_vllm_pin",
)


def ensure_writable_dir(path: Path) -> Path | None:
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    probe = path / ".write-test"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError:
        return None
    return path


def choose_cache_dir(preferred: str, fallback_name: str) -> Path:
    preferred_path = Path(preferred).expanduser()
    writable = ensure_writable_dir(preferred_path)
    if writable is not None:
        return writable
    fallback = Path(tempfile.gettempdir()) / "mint-cookbook" / fallback_name
    writable = ensure_writable_dir(fallback)
    if writable is None:
        raise RuntimeError(f"unable to create writable cache dir: {preferred_path} or {fallback}")
    return writable


def load_live_env() -> dict[str, str]:
    env = dict(os.environ)
    if ENV_PATH.is_file():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("export "):
                stripped = stripped[len("export ") :].lstrip()
            if "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            if key not in {"MINT_BASE_URL", "MINT_API_KEY"}:
                continue
            env.setdefault(key, value.strip().strip('"').strip("'"))

    hf_home = choose_cache_dir(env.get("HF_HOME", DEFAULT_HF_HOME), "chat-dpo-hf")
    env["HF_HOME"] = str(hf_home)
    hub_cache = choose_cache_dir(
        env.get("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub")),
        "chat-dpo-hf-hub",
    )
    env["HUGGINGFACE_HUB_CACHE"] = str(hub_cache)
    env["TRANSFORMERS_CACHE"] = str(hub_cache)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
    return rows


def tail(text: str, limit: int = 4000) -> str:
    return text if len(text) <= limit else text[-limit:]


def run_completed(cmd: list[str], *, cwd: Path, env: dict[str, str], timeout_s: int) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    if completed.returncode != 0:
        combined = (completed.stdout or "") + (completed.stderr or "")
        skip_if_infra_blocked(combined)
        raise AssertionError(
            f"command failed with exit code {completed.returncode}\n"
            f"stdout/stderr tail:\n{tail(combined)}"
        )
    return completed


def skip_if_infra_blocked(text: str) -> None:
    haystack = text.lower()
    for pattern in INFRA_BLOCKER_PATTERNS:
        if pattern.lower() in haystack:
            raise unittest.SkipTest(f"MinT sampler infrastructure unavailable: matched `{pattern}`")


def checkpoint_step_recorded(path: Path, step: int) -> bool:
    if not path.is_file():
        return False
    for row in read_jsonl(path):
        try:
            row_step = int(row.get("step"))
        except (TypeError, ValueError):
            continue
        if row_step == step and row.get("state_path"):
            return True
    return False


def latest_sampler_path(path: Path) -> str:
    for row in reversed(read_jsonl(path)):
        sampler_path = str(row.get("sampler_path") or "").strip()
        if sampler_path:
            return sampler_path
    raise AssertionError(f"missing sampler_path in {path}")


def run_async(coro):
    return asyncio.run(coro)


class TruncatePreferenceTokensTest(unittest.TestCase):
    def test_right_truncates_and_drops_completion_when_prompt_overflows(self):
        # Official tinker truncation drops tokens from the right. When the prompt
        # alone exceeds the budget, the completion suffix is the part that is lost.
        full_tokens = list(range(12))
        prefix_len = 10
        truncated, new_prefix_len = train.truncate_preference_tokens(
            full_tokens,
            prefix_len,
            max_length=6,
        )
        self.assertEqual(truncated, [0, 1, 2, 3, 4, 5])
        self.assertEqual(new_prefix_len, 6)
        completion = truncated[new_prefix_len:]
        self.assertEqual(completion, [])

    def test_right_truncation_keeps_prompt_head_and_completion_start(self):
        # When the budget falls inside the completion, the prompt head is kept in
        # full and only the completion tail is dropped.
        full_tokens = list(range(10))
        prefix_len = 3
        truncated, new_prefix_len = train.truncate_preference_tokens(
            full_tokens,
            prefix_len,
            max_length=4,
        )
        self.assertEqual(truncated, [0, 1, 2, 3])
        self.assertEqual(new_prefix_len, 3)
        self.assertEqual(truncated[new_prefix_len:], [3])

    def test_build_preference_datum_weights_only_surviving_completion_tokens(self):
        class FakeTokenizer:
            def apply_chat_template(self, messages, *, tokenize: bool, add_generation_prompt: bool):
                if add_generation_prompt:
                    return list(range(10))
                return list(range(14))

        datum, model_input, token_count = train.build_preference_datum(
            FakeTokenizer(),
            [{"role": "user", "content": "prompt"}],
            [{"role": "assistant", "content": "done"}],
            max_length=12,
        )
        self.assertEqual(token_count, 12)
        self.assertIsNotNone(model_input)
        weights = datum.loss_fn_inputs["weights"]
        weight_values = train.to_float_tensor(weights).tolist()
        self.assertEqual(len(weight_values), 11)
        self.assertGreater(sum(weight_values), 0.0)
        self.assertEqual(weight_values[-2:], [1.0, 1.0])


class RuntimeProbeTimeoutTest(unittest.TestCase):
    def test_blocking_result_timeout_returns_without_waiting_for_worker(self):
        probe_path = EXPERIMENT_DIR / "tests" / "wip" / "runtime_probe.py"
        spec = importlib.util.spec_from_file_location("runtime_probe", probe_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        probe_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe_module)

        class NeverResult:
            entered = threading.Event()

            def result(self):
                NeverResult.entered.set()
                time.sleep(10)

        async def run_probe() -> tuple[BaseException, float]:
            start = time.monotonic()
            try:
                await probe_module.resolve_probe_result_async(
                    NeverResult(),
                    label="never",
                    timeout=0.2,
                )
            except BaseException as exc:
                return exc, time.monotonic() - start
            raise AssertionError("expected resolve_probe_result_async() to time out")

        exc, elapsed = run_async(run_probe())
        self.assertTrue(NeverResult.entered.wait(timeout=1.0))
        self.assertIsInstance(exc, TimeoutError)
        self.assertIn("blocking result() stayed pending", str(exc))
        self.assertLess(elapsed, 1.0)

    def test_probe_custom_dpo_loss_contract(self):
        probe_path = EXPERIMENT_DIR / "tests" / "wip" / "runtime_probe.py"
        spec = importlib.util.spec_from_file_location("runtime_probe", probe_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        probe_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe_module)

        class FakeTokenizer:
            def apply_chat_template(self, messages, *, tokenize: bool, add_generation_prompt: bool):
                if add_generation_prompt:
                    return [10, 11, 12, 13]
                role = messages[-1]["role"]
                if role == "assistant":
                    content = messages[-1]["content"]
                    if content == "chosen":
                        return [10, 11, 12, 13, 21, 22]
                    if content == "rejected":
                        return [10, 11, 12, 13, 31, 32]
                raise AssertionError(f"unexpected messages: {messages}")

        row = {
            "pair_id": "probe-0001",
            "messages": [{"role": "user", "content": "prompt"}],
            "chosen": [{"role": "assistant", "content": "chosen"}],
            "rejected": [{"role": "assistant", "content": "rejected"}],
        }
        payload = train.build_pair_payload(FakeTokenizer(), row, max_length=32)
        datums = [payload["chosen_datum"], payload["rejected_datum"]]
        chosen_len = len(train.to_float_tensor(datums[0].loss_fn_inputs["weights"]).tolist())
        rejected_len = len(train.to_float_tensor(datums[1].loss_fn_inputs["weights"]).tolist())

        custom_dpo_loss_fn = probe_module.build_probe_custom_dpo_loss_fn(dpo_beta=0.1)

        loss, metrics = custom_dpo_loss_fn(
            datums,
            [
                [0.0] * chosen_len,
                [-1.0] * rejected_len,
            ],
        )
        self.assertGreater(float(loss.item()), 0.0)
        self.assertIn("dpo_loss", metrics)
        self.assertIn("accuracy", metrics)
        self.assertEqual(metrics["accuracy"], 1.0)


def interrupt_after_checkpoint(
    cmd: list[str], *, cwd: Path, env: dict[str, str], checkpoints_path: Path, step: int, timeout_s: int
) -> str:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        start_new_session=True,
    )
    lines: list[str] = []
    deadline = time.time() + timeout_s
    try:
        while time.time() < deadline:
            if proc.stdout is not None:
                ready, _, _ = select.select([proc.stdout], [], [], 0.2)
                if ready:
                    line = proc.stdout.readline()
                    if line:
                        lines.append(line)
            if checkpoint_step_recorded(checkpoints_path, step):
                break
            if proc.poll() is not None:
                break
        else:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)
            raise AssertionError(
                f"timed out waiting for checkpoint step {step}\noutput tail:\n{tail(''.join(lines))}"
            )

        remaining = proc.stdout.read() if proc.stdout is not None and proc.poll() is not None else ""
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=30)
            remaining = proc.stdout.read() if proc.stdout is not None else ""
        output = "".join(lines) + (remaining or "")
        if not checkpoint_step_recorded(checkpoints_path, step):
            skip_if_infra_blocked(output)
            raise AssertionError(
                f"missing checkpoint step {step} after interrupt\noutput tail:\n{tail(output)}"
            )
        return output
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)


class LiveChatDPOFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = load_live_env()
        missing = [key for key in ("MINT_BASE_URL", "MINT_API_KEY") if not cls.env.get(key)]
        if missing:
            raise unittest.SkipTest(f"missing live MinT env for chat-dpo tests: {', '.join(missing)}")
        if not TRAIN_PATH.is_file() or not EVAL_PATH.is_file():
            run_completed(
                BUILD_DATA_CMD,
                cwd=EXPERIMENT_DIR,
                env=cls.env,
                timeout_s=7200,
            )
        for path in (TRAIN_PATH, EVAL_PATH):
            if not path.is_file():
                raise RuntimeError(f"missing live test data path: {path}")

    def test_eval_only_live_smoke(self):
        with tempfile.TemporaryDirectory(prefix="chat-dpo-eval-only-") as tmpdir:
            log_path = Path(tmpdir) / "eval-only"
            run_completed(
                [
                    "uv",
                    "run",
                    "train.py",
                    "--eval-only",
                    "--base-model",
                    DEFAULT_BASE_MODEL,
                    "--eval-data",
                    EVAL_DATA_ARG,
                    "--eval-limit",
                    "2",
                    "--max-concurrent-requests",
                    "1",
                    "--log-path",
                    str(log_path),
                ],
                cwd=EXPERIMENT_DIR,
                env=self.env,
                timeout_s=1800,
            )
            run_data = read_json(log_path / "run.json")
            metrics = read_json(log_path / "eval" / "metrics.json")
            predictions = read_jsonl(log_path / "eval" / "predictions.jsonl")
            self.assertEqual(run_data["status"], "completed")
            self.assertEqual(run_data["args"]["eval_data"], EVAL_DATA_ARG)
            self.assertEqual(len(predictions), 2)
            self.assertEqual(metrics["eval_num_pairs"], 2.0)
            self.assertIn("eval_pair_accuracy", metrics)

    def test_train_live_smoke(self):
        self.skipTest(
            "Training live smoke is disabled on the current MinT endpoint: "
            "30B evaluation works, but training-step smoke remains too heavy here while smaller Qwen3 routes are pinned-node blocked."
        )
        with tempfile.TemporaryDirectory(prefix="chat-dpo-train-") as tmpdir:
            log_path = Path(tmpdir) / "train"
            completed = run_completed(
                [
                    "uv",
                    "run",
                    "train.py",
                    "--base-model",
                    DEFAULT_BASE_MODEL,
                    "--train-data",
                    TRAIN_DATA_ARG,
                    "--eval-data",
                    EVAL_DATA_ARG,
                    "--batch-size",
                    "2",
                    "--num-epochs",
                    "1",
                    "--max-steps",
                    "1",
                    "--save-every",
                    "1",
                    "--eval-every",
                    "0",
                    "--eval-limit",
                    "2",
                    "--max-concurrent-requests",
                    "1",
                    "--log-path",
                    str(log_path),
                ],
                cwd=EXPERIMENT_DIR,
                env=self.env,
                timeout_s=3000,
            )
            skip_if_infra_blocked((completed.stdout or "") + (completed.stderr or ""))
            run_data = read_json(log_path / "run.json")
            train_metrics = read_jsonl(log_path / "train" / "metrics.jsonl")
            checkpoint_rows = read_jsonl(log_path / "train" / "checkpoints.jsonl")
            eval_metrics = read_json(log_path / "eval" / "metrics.json")
            self.assertEqual(run_data["status"], "completed")
            self.assertEqual(run_data["reference_model"], DEFAULT_BASE_MODEL)
            self.assertNotIn("run_id", run_data)
            self.assertIn("METRIC train_steps=1.0000", completed.stdout)
            self.assertIn("METRIC train_total_steps=1.0000", completed.stdout)
            self.assertIn("METRIC train_duration_seconds=", completed.stdout)
            self.assertNotIn("train_steps_completed", completed.stdout)
            self.assertEqual([row["step"] for row in train_metrics], [1])
            expected_epoch_idx, expected_batch_idx = train.step_to_loop_position(
                1,
                n_batches=1,
                num_epochs=1,
            )
            self.assertEqual(checkpoint_rows[0]["step"], 1)
            self.assertEqual(checkpoint_rows[0]["epoch"], expected_epoch_idx)
            self.assertEqual(checkpoint_rows[0]["batch"], expected_batch_idx)
            self.assertEqual(
                checkpoint_rows[0]["name"],
                f"chat-dpo-train-{DEFAULT_MODEL_SLUG}-dpo-step-000001",
            )
            self.assertEqual(checkpoint_rows[-1]["step"], 1)
            self.assertEqual(checkpoint_rows[-1]["epoch"], expected_epoch_idx)
            self.assertEqual(checkpoint_rows[-1]["batch"], expected_batch_idx)
            self.assertTrue(checkpoint_rows[-1]["final"])
            self.assertEqual(
                checkpoint_rows[-1]["name"],
                f"chat-dpo-train-{DEFAULT_MODEL_SLUG}-dpo",
            )
            self.assertIn("state_path", checkpoint_rows[-1])
            self.assertIn("sampler_path", checkpoint_rows[-1])
            self.assertEqual(run_data["state_path"], checkpoint_rows[-1]["state_path"])
            self.assertEqual(run_data["sampler_path"], checkpoint_rows[-1]["sampler_path"])
            self.assertEqual(eval_metrics["eval_num_pairs"], 2.0)

    def test_resume_live_smoke(self):
        self.skipTest(
            "Resume live smoke is disabled on the current MinT endpoint: "
            "it depends on the same training-step path that is too heavy here while smaller Qwen3 routes are pinned-node blocked."
        )
        with tempfile.TemporaryDirectory(prefix="chat-dpo-resume-") as tmpdir:
            log_path = Path(tmpdir) / "resume"
            checkpoints_path = log_path / "train" / "checkpoints.jsonl"
            base_cmd = [
                "uv",
                "run",
                "train.py",
                "--base-model",
                DEFAULT_BASE_MODEL,
                "--train-data",
                TRAIN_DATA_ARG,
                "--eval-data",
                EVAL_DATA_ARG,
                "--batch-size",
                "1",
                "--num-epochs",
                "1",
                "--max-steps",
                "2",
                "--save-every",
                "1",
                "--eval-every",
                "0",
                "--eval-limit",
                "2",
                "--train-metrics-every",
                "1",
                "--train-print-every",
                "1",
                "--max-concurrent-requests",
                "1",
                "--log-path",
                str(log_path),
            ]
            interrupt_after_checkpoint(
                base_cmd,
                cwd=EXPERIMENT_DIR,
                env=self.env,
                checkpoints_path=checkpoints_path,
                step=1,
                timeout_s=3000,
            )
            checkpoint_rows = read_jsonl(checkpoints_path)
            self.assertEqual(checkpoint_rows[0]["step"], 1)

            resumed = run_completed(
                base_cmd,
                cwd=EXPERIMENT_DIR,
                env=self.env,
                timeout_s=3600,
            )
            skip_if_infra_blocked((resumed.stdout or "") + (resumed.stderr or ""))
            self.assertIn("Resuming from saved state:", resumed.stdout)
            self.assertIn("Resume bookkeeping: start_step=1", resumed.stdout)
            run_data = read_json(log_path / "run.json")
            train_metrics = read_jsonl(log_path / "train" / "metrics.jsonl")
            checkpoint_rows = read_jsonl(checkpoints_path)
            eval_metrics = read_json(log_path / "eval" / "metrics.json")
            self.assertEqual(run_data["status"], "completed")
            self.assertEqual([row["step"] for row in train_metrics], [1, 2])
            self.assertEqual(checkpoint_rows[0]["step"], 1)
            first_epoch_idx, first_batch_idx = train.step_to_loop_position(
                1,
                n_batches=2,
                num_epochs=1,
            )
            self.assertEqual(checkpoint_rows[0]["epoch"], first_epoch_idx)
            self.assertEqual(checkpoint_rows[0]["batch"], first_batch_idx)
            self.assertEqual(checkpoint_rows[1]["step"], 2)
            second_epoch_idx, second_batch_idx = train.step_to_loop_position(
                2,
                n_batches=2,
                num_epochs=1,
            )
            self.assertEqual(checkpoint_rows[1]["epoch"], second_epoch_idx)
            self.assertEqual(checkpoint_rows[1]["batch"], second_batch_idx)
            self.assertTrue(checkpoint_rows[-1]["final"])
            self.assertEqual(eval_metrics["eval_num_pairs"], 2.0)

    def test_eval_only_from_saved_sampler_checkpoint(self):
        self.skipTest(
            "Checkpoint-to-sampler live smoke is disabled on the current MinT endpoint: "
            "it requires the same training-step path that is too heavy here while smaller Qwen3 routes are pinned-node blocked."
        )
        with tempfile.TemporaryDirectory(prefix="chat-dpo-checkpoint-eval-") as tmpdir:
            root = Path(tmpdir)
            train_log_path = root / "train"
            eval_log_path = root / "eval-from-checkpoint"
            run_completed(
                [
                    "uv",
                    "run",
                    "train.py",
                    "--base-model",
                    DEFAULT_BASE_MODEL,
                    "--train-data",
                    TRAIN_DATA_ARG,
                    "--eval-data",
                    EVAL_DATA_ARG,
                    "--batch-size",
                    "2",
                    "--num-epochs",
                    "1",
                    "--max-steps",
                    "1",
                    "--save-every",
                    "1",
                    "--eval-every",
                    "0",
                    "--eval-limit",
                    "2",
                    "--max-concurrent-requests",
                    "1",
                    "--log-path",
                    str(train_log_path),
                ],
                cwd=EXPERIMENT_DIR,
                env=self.env,
                timeout_s=3000,
            )
            sampler_path = latest_sampler_path(train_log_path / "train" / "checkpoints.jsonl")

            completed = run_completed(
                [
                    "uv",
                    "run",
                    "train.py",
                    "--eval-only",
                    "--base-model",
                    sampler_path,
                    "--eval-data",
                    EVAL_DATA_ARG,
                    "--eval-limit",
                    "2",
                    "--max-concurrent-requests",
                    "1",
                    "--log-path",
                    str(eval_log_path),
                ],
                cwd=EXPERIMENT_DIR,
                env=self.env,
                timeout_s=1800,
            )
            skip_if_infra_blocked((completed.stdout or "") + (completed.stderr or ""))
            run_data = read_json(eval_log_path / "run.json")
            metrics = read_json(eval_log_path / "eval" / "metrics.json")
            predictions = read_jsonl(eval_log_path / "eval" / "predictions.jsonl")
            self.assertEqual(run_data["status"], "completed")
            self.assertTrue(run_data["args"]["eval_only"])
            self.assertEqual(run_data["args"]["base_model"], sampler_path)
            self.assertEqual(run_data["args"].get("load_checkpoint_path", ""), "")
            self.assertEqual(len(predictions), 2)
            self.assertEqual(metrics["eval_num_pairs"], 2.0)
            self.assertIn("METRIC eval_pair_accuracy=", completed.stdout)


if __name__ == "__main__":
    unittest.main()
