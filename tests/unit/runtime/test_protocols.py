"""runtime.protocols: the three shapes the rest of the package is written against."""

from __future__ import annotations

import dataclasses
import inspect

import mind_recursive as mr
import pytest

from mint_cookbook.runtime import protocols
from mint_cookbook.runtime.fake import FakeSampler, FakeServiceClient
from mint_cookbook.runtime.protocols import PublishResult, Sampler


async def test_the_fake_and_the_sdk_sampler_both_satisfy_the_protocol():
    sampler = await FakeServiceClient().create_sampler_async(base_model="fake-model")
    assert isinstance(sampler, FakeSampler) and isinstance(sampler, Sampler)
    assert issubclass(mr.Sampler, Sampler)
    assert not isinstance(object(), Sampler)


def test_the_protocol_asks_for_nothing_the_sdk_sampler_lacks():
    wanted = inspect.signature(Sampler.sample_async).parameters
    native = inspect.signature(mr.Sampler.sample_async).parameters
    assert set(wanted) <= set(native)
    keyword_only, either = inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
    for name, param in wanted.items():  # a keyword-only protocol parameter is met by one the SDK takes by name
        assert native[name].kind == param.kind or (param.kind == keyword_only and native[name].kind == either), name


def test_publish_result_is_a_frozen_value_with_exactly_four_fields():
    assert [f.name for f in dataclasses.fields(PublishResult)] == ["sampler", "save_s", "ready_s", "warmup_attempts"]
    result = PublishResult(sampler=object(), save_s=1.0, ready_s=2.0, warmup_attempts=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.save_s = 3.0


def test_no_free_form_options_and_no_out_parameters():
    """Iron rule 3: a publisher is ``(trainer, policy_version) -> PublishResult``, nothing else."""
    source = inspect.getsource(protocols)
    assert "**options" not in source and "stats" not in source
    assert "Callable[[Any, int], Awaitable[PublishResult]]" in source
