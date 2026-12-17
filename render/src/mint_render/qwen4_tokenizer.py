"""Offline Qwen4 tokenizer for training and preview. Load data files only."""

from __future__ import annotations

import json
from pathlib import Path

from tiktoken import Encoding
from tiktoken.load import load_tiktoken_bpe
from transformers import Qwen2VLImageProcessorPil

from mint_render.exceptions import RendererError


class Qwen4Tokenizer:
    """Keep protocol tokens separate from literal text in user and assistant messages."""

    def __init__(self, source: Path):
        try:
            config = json.loads((source / "tokenizer_config.json").read_text())
            self.vocab_size = json.loads((source / "config.json").read_text())["text_config"]["vocab_size"]
            ranks = load_tiktoken_bpe(str(source / "tiktoken.model"))
        except (OSError, KeyError, ValueError) as exc:
            raise RendererError(f"Invalid Qwen4 tokenizer files: {source}") from exc

        # Qwen4 reserves every ID beyond the BPE ranks, including unnamed tokens.
        named = config["added_tokens_decoder"]
        special = {
            named[str(i)]["content"] if str(i) in named else f"<|reserved_token_{i}|>": i
            for i in range(len(ranks), self.vocab_size)
        }
        self._encoding = Encoding(
            name="qwen4",
            pat_str=config["pretokenize_regex"],
            mergeable_ranks=ranks,
            special_tokens=special,
            explicit_n_vocab=self.vocab_size,
        )
        self.all_special_tokens = list(special)
        self.eos_token_id = special[config["eos_token"]]
        self.pad_token_id = special[config["pad_token"]]
        self.image_processor = Qwen2VLImageProcessorPil.from_pretrained(source, local_files_only=True)

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self._encoding.encode(text, allowed_special="all")
        return self._encoding.encode_ordinary(text)

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        # No implicit BOS or EOS. Control tokens in the prompt are explicit.
        return self.tokenize_segment(text, allow_special=True)

    def decode(self, token_ids: list[int] | int, *, skip_special_tokens: bool = False) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        if skip_special_tokens:
            ids = [i for i in ids if not self._encoding.is_special_token(i)]
        return self._encoding.decode(ids)

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        return self._encoding.decode_single_token_bytes(token_id)
