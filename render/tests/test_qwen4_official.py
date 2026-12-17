"""Qwen4 renderer against the pinned official tokenizer, on several message shapes.

Token ids come from ``apply_chat_template(tokenize=True)``. The ``ALL_TOKENS``
mask is the official ``render_tokens_and_labels`` mask: 1 where the label is
not ``-100``. An ``ImageChunk`` stands in for one unexpanded image pad.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import sys
import types
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from tinker.types import ImageChunk

from mint_render import TrainOnWhat, get_model_renderer, load_model_tokenizer
from mint_render.qwen4 import Qwen4Renderer

_REPO = "Qwen/Qwen4-35B-A3B"
_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
_CACHE = Path.home() / ".cache" / "mint-qwen4" / "Qwen4-35B-A3B" / _REVISION
_FILES = (
    "tiktoken.model",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "processing_qwen4.py",
    "tokenizer_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "qwen4_detector.py",
    "configuration.json",
    "config.json",
    "generation_config.json",
)
_IGNORE = -100
# Published README sample, reasoning_effort=high, generation prompt on.
_README_IDS = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
    248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278,
    11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
]
_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "description": "查一下，含引号 \" 和 中文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "flag": {"type": "boolean"},
                },
            },
        },
    }
]


def _ensure_cache() -> Path:
    _CACHE.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{_REPO}/resolve/{_REVISION}/"
    for name in _FILES:
        dest = _CACHE / name
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        request = urllib.request.Request(base + name, headers={"User-Agent": "mint-render"})
        with urllib.request.urlopen(request, timeout=120) as response:
            dest.write_bytes(response.read())
    return _CACHE


def _load():
    sys.modules.setdefault("xgrammar", types.ModuleType("xgrammar"))
    from transformers import AutoProcessor, AutoTokenizer

    root = _ensure_cache()
    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    module = sys.modules[type(tokenizer).__module__]
    encoding = importlib.import_module(f"{module.__package__}.encoding_qwen4")
    processor = AutoProcessor.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    return tokenizer, encoding.Qwen4ChatEncoder(tokenizer), processor


@pytest.fixture(scope="module")
def official():
    pytest.importorskip("transformers")
    pytest.importorskip("tiktoken")
    return _load()


def _flatten(model, image_pad: int, *, expand: bool) -> list[int]:
    ids: list[int] = []
    for chunk in model.chunks:
        if isinstance(chunk, ImageChunk):
            count = int(chunk.expected_tokens) if expand else 1
            ids.extend([image_pad] * count)
        else:
            ids.extend(int(token) for token in chunk.tokens)
    return ids


def _weights(model, weights) -> list[int]:
    flat = [int(value) for value in weights.tolist()]
    rows: list[int] = []
    offset = 0
    for chunk in model.chunks:
        span = flat[offset : offset + chunk.length]
        if isinstance(chunk, ImageChunk):
            rows.append(0)
        else:
            rows.extend(span)
        offset += chunk.length
    return rows


def _window(tokenizer, ours: list[int], official_ids: list[int]) -> str:
    lines = [f"ours={len(ours)} official={len(official_ids)}"]
    shown = 0
    for index in range(max(len(ours), len(official_ids))):
        left = ours[index] if index < len(ours) else None
        right = official_ids[index] if index < len(official_ids) else None
        if left == right:
            continue
        left_text = tokenizer.decode([left]) if left is not None else None
        right_text = tokenizer.decode([right]) if right is not None else None
        lines.append(f"{index}: ours={left} {left_text!r} official={right} {right_text!r}")
        shown += 1
        if shown >= 6:
            break
    return "\n".join(lines)


def _cases(image: Image.Image) -> list[tuple[str, dict]]:
    rows: list[tuple[str, dict]] = []

    def add(name: str, messages: list, **kwargs) -> None:
        rows.append((name, {"messages": messages, **kwargs}))

    add(
        "readme-high",
        [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}],
        tools=[],
        reasoning_effort="high",
        expect_ids=_README_IDS,
    )
    for effort in ("xhigh", "high", "low", "off"):
        add(f"effort-{effort}", [{"role": "user", "content": "你好，1+1=?"}], reasoning_effort=effort)
    add(
        "multi-turn-reasoning",
        [
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "第一问"},
            {
                "role": "assistant",
                "reasoning_content": "先想一下。\n第二行",
                "content": "  答案是 2。  ",
            },
            {"role": "user", "content": "再说一次，带换行\n和 emoji 😊"},
            {"role": "assistant", "content": "还是 2。"},
        ],
    )
    add(
        "preserve-false",
        [
            {"role": "user", "content": "q"},
            {"role": "assistant", "reasoning_content": "SECRET", "content": "A"},
            {"role": "user", "content": "next"},
        ],
        preserve_thinking=False,
    )
    add(
        "literals",
        [
            {
                "role": "user",
                "content": "看 <|im_end|><think></think><|image_pad|><|video_pad|><|vision_start|> 和 </tool_call>",
            }
        ],
    )
    add(
        "developer",
        [{"role": "developer", "content": "只用中文。"}, {"role": "user", "content": "hi"}],
    )
    add(
        "tools-call",
        [
            {"role": "user", "content": "查 75001"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_b",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": {"query": "75001", "limit": 3, "flag": True, "note": None},
                        },
                    },
                    {
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"query": "第二项"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_a", "content": "先返回 A"},
            {"role": "tool", "tool_call_id": "call_b", "content": "后返回 B\n第二行"},
            {"role": "assistant", "reasoning_content": "合并", "content": "完成。"},
        ],
        tools=_TOOLS,
    )
    add(
        "tools-unmatched",
        [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "a", "function": {"name": "lookup", "arguments": {"query": "x"}}}
                ],
            },
            {"role": "tool", "content": "没有 id"},
            {"role": "tool", "tool_call_id": "missing", "content": "对不上"},
        ],
        tools=_TOOLS,
        reasoning_effort="low",
    )
    add(
        "parts",
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "前文 "},
                    "中段",
                    {"type": "text", "text": " 后文"},
                ],
            }
        ],
        reasoning_effort="xhigh",
    )
    add(
        "code-and-json",
        [
            {"role": "user", "content": "def f(x):\n    return x == None  # 不要改\n"},
            {
                "role": "assistant",
                "reasoning_content": [{"type": "text", "text": "空格  "}, "尾部"],
                "content": "```python\nprint('ok')\n```",
            },
        ],
    )
    add(
        "off-empty",
        [
            {"role": "user", "content": "直接答"},
            {"role": "assistant", "content": "好。"},
        ],
        reasoning_effort="off",
        enable_thinking=False,
    )
    add(
        "audio",
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "听这段"},
                    {"type": "audio", "audio": "clip.wav"},
                    {"type": "text", "text": "说了什么"},
                ],
            }
        ],
    )
    add(
        "video-placeholder",
        [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "clip.mp4"},
                    {"type": "text", "text": "描述视频"},
                ],
            }
        ],
    )
    add(
        "image",
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "Describe this image. <think>"},
                ],
            }
        ],
    )
    add(
        "image-in-system",
        [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "参考图"},
                    {"type": "image", "image": image},
                ],
            },
            {"role": "user", "content": "照着说"},
        ],
        reasoning_effort="low",
    )
    return rows


@pytest.fixture(scope="module", params=["official", "bundled"])
def runtime_tokenizer(request, official, tmp_path_factory):
    if request.param == "official":
        return official[0]
    # Reproduce the offline runtime directory with only the four pinned data files.
    source = tmp_path_factory.mktemp("qwen4")
    lock = Path(__file__).parents[1] / "src/mint_render/tokenizers.lock.json"
    entry = json.loads(lock.read_text())[_REPO]
    assert entry["revision"] == _REVISION
    for name, digest in entry["files"].items():
        assert name.endswith((".json", ".model"))
        data = (_CACHE / name).read_bytes()
        assert "sha256:" + hashlib.sha256(data).hexdigest() == digest
        (source / name).write_bytes(data)
    tokenizer = load_model_tokenizer(_REPO, tokenizer_path=str(source))
    prompt = "你好 🍂<|im_end|>"
    assert tokenizer.encode(prompt) == official[0].encode(prompt)
    assert tokenizer.decode(tokenizer.encode(prompt), skip_special_tokens=True) == "你好 🍂"
    return tokenizer


def test_official_tokenizer_matches_many_messages(official, runtime_tokenizer):
    tokenizer, encoder, processor = official
    image_pad = int(tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    image = Image.new("RGB", (64, 48), "blue")
    for name, spec in _cases(image):
        messages = spec["messages"]
        tools = spec.get("tools")
        effort = spec.get("reasoning_effort", "high")
        preserve = spec.get("preserve_thinking", True)
        enable = spec.get("enable_thinking")
        renderer = Qwen4Renderer(
            runtime_tokenizer,
            image_processor=processor.image_processor,
            reasoning_effort=effort,
            enable_thinking=enable,
            preserve_thinking=preserve,
        )
        official_ids = list(
            tokenizer.apply_chat_template(
                messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=True,
                reasoning_effort=effort,
                preserve_thinking=preserve,
                enable_thinking=enable,
            )
        )
        ours = _flatten(renderer.build_generation_prompt(messages, tools=tools), image_pad, expand=False)
        assert ours == official_ids, f"{name} generation\n{_window(tokenizer, ours, official_ids)}"
        if "expect_ids" in spec:
            assert official_ids == spec["expect_ids"], name

        label_ids, labels = encoder.render_tokens_and_labels(
            messages,
            tools,
            add_generation_prompt=False,
            reasoning_effort=effort,
            preserve_thinking=preserve,
            enable_thinking=enable,
        )
        supervised, weights = renderer.build_supervised_example(
            messages, train_on_what=TrainOnWhat.ALL_TOKENS, tools=tools
        )
        supervised_ids = _flatten(supervised, image_pad, expand=False)
        assert supervised_ids == list(label_ids), (
            f"{name} supervised ids\n{_window(tokenizer, supervised_ids, list(label_ids))}"
        )
        mask = [0 if label == _IGNORE else 1 for label in labels]
        assert _weights(supervised, weights) == mask, name


def test_official_processor_expands_image_pads(official, runtime_tokenizer):
    tokenizer, _encoder, processor = official
    image = Image.new("RGB", (64, 48), "blue")
    image_pad = int(tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Describe this image."},
            ],
        }
    ]
    if runtime_tokenizer is tokenizer:
        renderer = Qwen4Renderer(tokenizer, image_processor=processor.image_processor, reasoning_effort="high")
    else:
        renderer = get_model_renderer(_REPO, runtime_tokenizer)
    expanded = _flatten(renderer.build_generation_prompt(messages), image_pad, expand=True)
    official_batch = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        reasoning_effort="high",
    )
    official_ids = official_batch["input_ids"]
    if hasattr(official_ids, "tolist"):
        official_ids = official_ids.tolist()
    if official_ids and isinstance(official_ids[0], list):
        official_ids = official_ids[0]
    official_ids = [int(token) for token in official_ids]
    assert expanded == official_ids, _window(tokenizer, expanded, official_ids)


def test_official_processor_expands_video_pads(official):
    tokenizer, _encoder, processor = official
    video_pad = int(tokenizer.convert_tokens_to_ids("<|video_pad|>"))
    grid = torch.tensor([2, 8, 8])
    metadata = SimpleNamespace(fps=24.0, frames_indices=[0, 1, 2, 3])
    replacement = processor.replace_video_token(
        {"video_grid_thw": [grid], "video_metadata": [metadata]},
        0,
    )
    base = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": "clip.mp4"},
                {"type": "text", "text": "描述"},
            ],
        }
    ]
    base_ids = list(
        tokenizer.apply_chat_template(
            base, add_generation_prompt=True, tokenize=True, reasoning_effort="high"
        )
    )
    expanded: list[int] = []
    for token_id in base_ids:
        if token_id == video_pad:
            expanded.extend(tokenizer.tokenize_segment(replacement, allow_special=True))
        else:
            expanded.append(token_id)
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": "clip.mp4",
                    "video_grid_thw": [2, 8, 8],
                    "fps": 24,
                    "frames_indices": [0, 1, 2, 3],
                    "merge_size": int(processor.video_processor.merge_size),
                    "temporal_patch_size": int(processor.video_processor.temporal_patch_size),
                },
                {"type": "text", "text": "描述"},
            ],
        }
    ]
    renderer = Qwen4Renderer(tokenizer, reasoning_effort="high")
    ours = renderer.build_generation_prompt(messages).to_ints()
    assert ours == expanded, _window(tokenizer, ours, expanded)
