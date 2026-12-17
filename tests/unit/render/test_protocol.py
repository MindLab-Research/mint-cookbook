"""render.protocol: the Renderer contract and reasoning-block splitting."""

from __future__ import annotations

import inspect

import pytest

from mint_cookbook import render
from mint_cookbook.render import Renderer, SimpleTextRenderer, split_thinking

TAGS = {"open_tag": "<think>", "close_tag": "</think>"}


@pytest.mark.parametrize(("text", "starts_in_thinking", "expected"), [
    ("plain answer", False, (None, "plain answer", True)),
    ("<think>why</think>answer", False, ("why", "answer", True)),
    ("why</think>answer", True, ("why", "answer", True)),  # the prompt opened the block
    ("<think>cut off", False, ("cut off", "", False)),
    ("cut off", True, ("cut off", "", False)),  # an unfinished thought has no visible content
    ("a</think>b</think>c", True, ("a", "b</think>c", True)),  # only the first close ends the reasoning
])
def test_split_thinking(text, starts_in_thinking, expected):
    assert split_thinking(text, starts_in_thinking=starts_in_thinking, **TAGS) == expected


def test_the_simple_renderer_is_a_renderer_and_an_arbitrary_object_is_not():
    assert isinstance(SimpleTextRenderer(), Renderer)
    assert not isinstance(object(), Renderer)


def test_there_is_no_incremental_prompt_api():
    """Multi-turn control flow is the recipe's: the package has no ``MultiTurnRenderer`` / ``extend_prompt``."""
    assert not hasattr(render, "MultiTurnRenderer")
    for module in (render.protocol, render.chat):
        source = inspect.getsource(module)
        assert "class MultiTurnRenderer" not in source and "def extend_prompt" not in source
