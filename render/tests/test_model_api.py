"""模型解析与训练/预览共用监督规则的契约。"""
import pytest

import mint_render
from mint_render.models import RenderModel
from mint_render.training import RENDER_TYPES, base_supervision_policy, build_datum
from mint_render.preview import RenderOptions, render_row


def test_context_suffix_only_changes_render_lookup():
    plain = mint_render.resolve_model("deepseek-ai/DeepSeek-V4.1-Flash-1017")
    assert mint_render.resolve_model("deepseek-ai/DeepSeek-V4.1-Flash-1017:512K") == plain
    assert mint_render.resolve_model("deepseek-ai/DeepSeek-V4.1-Flash-1017:256k") == plain
    with pytest.raises(mint_render.RendererError):
        mint_render.resolve_model("deepseek-ai/DeepSeek-V4.1-Flash-unknown:512K")


def test_new_render_binding_is_owned_by_cookbook(monkeypatch):
    from mint_render import models
    model = RenderModel("vendor/new-model", "Qwen/Qwen3.8-27B", "MindLab/qwen38")
    monkeypatch.setattr(models, "_MODELS", (*models._MODELS, model))
    assert mint_render.resolve_model(model.name) == model


@pytest.mark.parametrize("policy", ["all_assistant_messages", "all_messages", "follow_loss_mask"])
@pytest.mark.parametrize("train_on_cot", [True, False])
def test_real_tokenizer_training_preview_parity(policy, train_on_cot):
    pytest.importorskip("transformers")
    model = "Qwen/Qwen3.8-27B"
    try:
        tokenizer = mint_render.load_model_tokenizer(model)
    except OSError:
        pytest.skip("real tokenizer is not cached")
    renderer = mint_render.get_model_renderer(model, tokenizer, train_on_cot=train_on_cot)
    row = {
        "messages": [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "reasoning_content": "思考", "content": "回答"},
        ],
        "loss_mask": [0, 1],
        "train_on_what": policy,
    }
    row["messages"] = mint_render.resolve_model(model).normalize_messages(row["messages"])
    datum = build_datum(row, renderer, 0, RENDER_TYPES.train_on_what(base_supervision_policy(policy)))
    preview = render_row(row, RenderOptions(model, train_on_what=policy, train_on_cot=train_on_cot))
    assert datum.model_input.length + 1 == preview["stats"]["total_tokens"]
    assert sum(datum.loss_fn_inputs["weights"].tolist()) == preview["stats"]["supervised_tokens"]
    assert preview["attribution"] == "renderer-structure"


def test_unknown_preview_model_has_stable_error():
    from mint_render.preview import RenderRequestError
    with pytest.raises(RenderRequestError) as exc:
        render_row({"messages": []}, RenderOptions("vendor/unknown"))
    assert exc.value.status == 422
    assert exc.value.code == "base_model_unsupported"


def test_reasoning_capabilities_and_validation_are_shared():
    from types import SimpleNamespace
    from mint_render.training import reasoning_effort_label, renderer_reasoning_effort, reasoning_effort_scope, RowInvalidError
    assert reasoning_effort_label(75) == "high"
    renderer = SimpleNamespace(reasoning_effort=75)
    assert renderer_reasoning_effort(renderer) == "high"
    with reasoning_effort_scope(renderer, "high", []):
        pass
    with pytest.raises(RowInvalidError):
        reasoning_effort_scope(renderer, "low", [])
    assert renderer_reasoning_effort(SimpleNamespace(reasoning_effort=0.9)) == "0.9"
    renderer.enable_thinking = False
    assert renderer_reasoning_effort(renderer) == "none"
    with reasoning_effort_scope(renderer, "none", []):
        pass
    with reasoning_effort_scope(SimpleNamespace(), "custom", []):
        pass
