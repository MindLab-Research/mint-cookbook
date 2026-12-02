import importlib.util
from argparse import Namespace
import unittest
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parents[1]


def load_train_module():
    spec = importlib.util.spec_from_file_location("vitabench_train", EXPERIMENT_DIR / "train.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load vitabench train.py module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ResolveSamplerReferenceModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_train_module()

    def test_prefers_sampler_base_model_from_client(self):
        class FakeSampler:
            def get_base_model(self):
                return "Qwen/Qwen3-30B-A3B-Instruct-2507"

        reference_model, source = self.train.resolve_sampler_reference_model(
            sampling_client=FakeSampler(),
            model="tinker://owner/model/sampler_weights/checkpoint",
            fallback_reference_model="Qwen/Qwen3.6-35B-A3B",
            experiment_default_reference_model="Qwen/Qwen3.6-35B-A3B",
        )

        self.assertEqual(reference_model, "Qwen/Qwen3-30B-A3B-Instruct-2507")
        self.assertEqual(source, "sampler.get_base_model")

    def test_falls_back_to_transport_reference_model(self):
        class FakeSampler:
            def get_base_model(self):
                raise RuntimeError("not available")

        reference_model, source = self.train.resolve_sampler_reference_model(
            sampling_client=FakeSampler(),
            model="tinker://owner/model/sampler_weights/checkpoint",
            fallback_reference_model="Qwen/Qwen3.6-35B-A3B",
            experiment_default_reference_model="Qwen/Qwen3.6-35B-A3B",
        )

        self.assertEqual(reference_model, "Qwen/Qwen3.6-35B-A3B")
        self.assertEqual(source, "transport.reference_model")

    def test_returns_base_model_directly_for_non_sampler(self):
        reference_model, source = self.train.resolve_sampler_reference_model(
            sampling_client=None,
            model="Qwen/Qwen3.6-35B-A3B",
            fallback_reference_model="",
            experiment_default_reference_model="Qwen/Qwen3.6-35B-A3B",
        )

        self.assertEqual(reference_model, "Qwen/Qwen3.6-35B-A3B")
        self.assertEqual(source, "base_model")

    def test_build_resolved_eval_run_config_accepts_runtime_reference_override(self):
        manifest = {
            "path": "data/eval/delivery/full.jsonl",
            "task_set_name": "delivery",
            "domain": "delivery",
            "dataset_kind": "full",
            "language": "chinese",
            "task_count": 100,
            "num_trials": 1,
            "max_steps": 300,
            "evaluation_type": "trajectory",
            "enable_think": True,
            "max_concurrency": 32,
            "agent_llm": "Qwen/Qwen3.6-35B-A3B",
            "user_llm": "zai-org/glm-5.1",
            "evaluator_llm": "zai-org/glm-5.1",
        }
        args = Namespace(
            base_model="tinker://owner/model/sampler_weights/checkpoint",
            user_model="zai-org/glm-5.1",
            evaluator_model="zai-org/glm-5.1",
            language="",
            num_trials=0,
            max_steps=0,
            eval_max_tokens=0,
            eval_max_input_tokens=65536,
            eval_temperature=0.0,
            eval_top_p=1.0,
            max_concurrent_requests=0,
            enable_think=False,
            agent_reference_model="Qwen/Qwen3.6-35B-A3B",
        )

        resolved = self.train.build_resolved_eval_run_config(
            manifest,
            args,
            agent_reference_model="Qwen/Qwen3-30B-A3B-Instruct-2507",
            agent_reference_model_source="sampler.get_base_model",
        )

        self.assertEqual(resolved["agent_llm"], "tinker://owner/model/sampler_weights/checkpoint")
        self.assertEqual(
            resolved["agent_reference_model"],
            "Qwen/Qwen3-30B-A3B-Instruct-2507",
        )
        self.assertEqual(
            resolved["agent_reference_model_source"],
            "sampler.get_base_model",
        )


if __name__ == "__main__":
    unittest.main()
