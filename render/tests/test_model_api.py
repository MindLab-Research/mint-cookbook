"""模型别名解析和思考字段适配。"""
import pytest

import mint_render
from mint_render.models import RenderModel


def test_muse_glimmer_model_binding():
    model = mint_render.resolve_model("meta-models/Muse-Glimmer-30B")
    assert model.tokenizer == model.name
    assert model.renderer == "muse_glimmer"
    assert mint_render.resolve_model("muse-glimmer-30b") == model
    assert mint_render.resolve_model("muse_glimmer") == model
    assert model in mint_render.supported_models()


def test_qwen4_model_binding():
    model = mint_render.resolve_model("Qwen/Qwen4-35B-A3B")
    assert model.tokenizer == "Qwen/Qwen4-35B-A3B"
    assert model.renderer == "MindLab/qwen4"
    assert mint_render.resolve_model("qwen/qwen4-35b-a3b:512K") == model
    assert model in mint_render.supported_models()


def test_context_suffix_only_changes_render_lookup():
    plain = mint_render.resolve_model("deepseek-ai/DeepSeek-V4.1-Flash-1017")
    assert mint_render.resolve_model("deepseek-ai/DeepSeek-V4.1-Flash-1017:512K") == plain
    assert mint_render.resolve_model("deepseek-ai/DeepSeek-V4.1-Flash-1017:256k") == plain
    with pytest.raises(mint_render.RendererError):
        mint_render.resolve_model("deepseek-ai/DeepSeek-V4.1-Flash-unknown:512K")


@pytest.mark.parametrize("suffix", [":1M", ":1m", ":1024K", ":1048576"])
def test_context_suffix_on_deepseek_alias(suffix):
    alias = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert mint_render.resolve_model(alias + suffix) == mint_render.resolve_model(alias)


@pytest.mark.parametrize("suffix", [":0M", ":1MB", ":1M:other"])
def test_invalid_context_suffix_is_not_an_alias(suffix):
    with pytest.raises(mint_render.RendererError):
        mint_render.resolve_model("deepseek-ai/DeepSeek-V4.1-Flash-1214" + suffix)


def test_new_render_binding_is_owned_by_cookbook(monkeypatch):
    from mint_render import models
    model = RenderModel("vendor/new-model", "Qwen/Qwen3.8-27B", "MindLab/qwen38", ("mock-model:1M",))
    monkeypatch.setattr(models, "_MODELS", (*models._MODELS, model))
    assert mint_render.resolve_model(model.name) == model
    assert mint_render.resolve_model("mock-model:1M") == model


def test_render_model_adapts_reasoning_without_mutating_input():
    plain = RenderModel("plain", "", "example")
    inline = RenderModel("inline", "", "example", reasoning_in_content=True)
    row = [{"role": "assistant", "reasoning_content": "why", "content": "answer"}]
    assert inline.adapt_messages(row)[0]["content"] == [
        {"type": "thinking", "thinking": "why"},
        {"type": "text", "text": "answer"},
    ]
    assert plain.adapt_messages(row) == row
    assert row[0]["reasoning_content"] == "why"
    with pytest.raises(ValueError, match="either reasoning_content"):
        inline.adapt_messages([dict(row[0], content=[{"type": "thinking", "thinking": "again"}])])
