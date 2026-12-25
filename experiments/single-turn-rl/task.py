"""Single-turn task: parse one structured answer, look up its table score, and shape the reward."""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

PART_COUNT = 4
DEFAULT_ALLOWED_ATTRS = frozenset({-1, 0, 1})
DEFAULT_BASE_ATTR = 2


def canonical_parts(parts: tuple[str, str, str, str]) -> tuple[str, str, str, str]:
    return min(parts[i:] + parts[:i] for i in range(4))


def overlong_soft_penalty(n_tokens: int, *, max_tokens: int, buffer_tokens: int, max_penalty: float) -> float:
    """Linear penalty once the response enters the last ``buffer_tokens`` of the budget."""
    if buffer_tokens <= 0 or max_penalty <= 0.0:
        return 0.0
    threshold = max(0, max_tokens - buffer_tokens)
    if n_tokens <= threshold:
        return 0.0
    frac = min(1.0, (n_tokens - threshold) / float(buffer_tokens))
    return float(max_penalty * frac)


def _csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = [name.lstrip("\ufeff") for name in (reader.fieldnames or [])]
        rows = [{key.lstrip("\ufeff"): value for key, value in row.items()} for row in reader]
        return fieldnames, rows


def _find_prompt(base: Path) -> Path:
    preferred = base / "prompt.txt"
    if preferred.is_file():
        return preferred
    texts = sorted(path for path in base.glob("*.txt") if path.is_file())
    if len(texts) != 1:
        raise FileNotFoundError(f"{base} needs prompt.txt, or exactly one .txt prompt file")
    return texts[0]


def _find_item_table(base: Path) -> Path:
    preferred = base / "items.csv"
    if preferred.is_file():
        return preferred
    matches = []
    for path in sorted(base.glob("*.csv")):
        fields, _rows = _csv_rows(path)
        lowered = {name.lower() for name in fields}
        if "id" in lowered and "charge" in lowered:
            matches.append(path)
    if len(matches) != 1:
        raise FileNotFoundError(f"{base} needs one item table with id and charge columns")
    return matches[0]


def _find_score_table(base: Path) -> Path:
    preferred = base / "table.csv"
    if preferred.is_file():
        return preferred
    matches = []
    for path in sorted(base.glob("*.csv")):
        fields, _rows = _csv_rows(path)
        lowered = {name.lower() for name in fields}
        if {"lig1", "lig2", "lig3", "lig4"} <= lowered or {"p1", "p2", "p3", "p4"} <= lowered:
            matches.append(path)
    if len(matches) != 1:
        raise FileNotFoundError(f"{base} needs one score table with four part columns")
    return matches[0]


def _part_fields(fields: list[str]) -> tuple[str, str, str, str]:
    lowered = {name.lower(): name for name in fields}
    if {"lig1", "lig2", "lig3", "lig4"} <= set(lowered):
        return tuple(lowered[f"lig{i}"] for i in range(1, 5))  # type: ignore[return-value]
    if {"p1", "p2", "p3", "p4"} <= set(lowered):
        return tuple(lowered[f"p{i}"] for i in range(1, 5))  # type: ignore[return-value]
    raise ValueError("score table needs four part columns")


def _score_field(fields: list[str], part_fields: tuple[str, str, str, str]) -> str:
    lowered = {name.lower(): name for name in fields}
    for candidate in ("score", "gap", "homo_lumo_gap"):
        if candidate in lowered:
            return lowered[candidate]
    reserved = {name.lower() for name in part_fields} | {"id", "polarisability"}
    extras = [name for name in fields if name.lower() not in reserved]
    if len(extras) == 1:
        return extras[0]
    raise ValueError("score table needs one score column")


def infer_answer_format(prompt_text: str, item_ids: list[str]) -> tuple[re.Pattern[str], re.Pattern[str], str]:
    """Read the answer marker and prefix from the local prompt, and the part token from item ids."""
    marker = "FINAL"
    prefix = ""
    example = re.search(r"(?im)^\s*(FINAL\w*)\s*[:=]\s*([A-Za-z0-9]+)_", prompt_text)
    if example:
        marker = example.group(1)
        prefix = example.group(2)
    if item_ids and all(re.fullmatch(r"[A-Z0-9]+-subgraph-\d+", item) for item in item_ids):
        token = r"[A-Z0-9]+-subgraph-\d+"
    else:
        token = r"[A-Za-z0-9-]+"
    line_re = re.compile(rf"(?im)^\s*{re.escape(marker)}\s*[:=]\s*(\S+)")
    body = "_".join([token] * PART_COUNT)
    answer_re = re.compile(rf"{re.escape(prefix)}_{body}" if prefix else body)
    return line_re, answer_re, prefix


@dataclass(frozen=True)
class EvalResult:
    score: float | None
    valid: bool
    status: str
    answer: str | None
    canonical_str: str | None
    total_attr: int | None
    format_ok: bool
    attr_ok: bool


class ScoreTable:
    """Constant-time score lookup, keyed by the rotation-canonical part tuple."""

    def __init__(self, item_csv: str | Path, table_csv: str | Path, prompt_text: str,
                 allowed_attrs: frozenset[int] = DEFAULT_ALLOWED_ATTRS) -> None:
        self.allowed_attrs = allowed_attrs
        self.item_index: dict[str, int] = {}
        self.attrs: dict[str, int] = {}
        item_fields, item_rows = _csv_rows(Path(item_csv))
        id_field = next(name for name in item_fields if name.lower() == "id")
        attr_field = next(name for name in item_fields if name.lower() == "charge")
        for index, row in enumerate(item_rows):
            item = row[id_field]
            self.item_index[item] = index
            self.attrs[item] = int(row[attr_field])

        table_fields, table_rows = _csv_rows(Path(table_csv))
        part_fields = _part_fields(table_fields)
        score_field = _score_field(table_fields, part_fields)
        self.scores: dict[tuple[int, int, int, int], float] = {}
        for row in table_rows:
            parts = tuple(row[name] for name in part_fields)
            try:
                key = self._key(canonical_parts(parts))  # type: ignore[arg-type]
            except KeyError:
                continue
            self.scores[key] = float(row[score_field])
        if not self.scores:
            raise ValueError("score table has no usable rows")
        self.max_score = max(self.scores.values())
        self.line_re, self.answer_re, self.prefix = infer_answer_format(prompt_text, list(self.item_index))

    def _key(self, parts: tuple[str, str, str, str]) -> tuple[int, int, int, int]:
        return tuple(self.item_index[item] for item in parts)  # type: ignore[return-value]

    def canonical_answer(self, answer: str) -> tuple[str, str, str, str]:
        if self.prefix and not answer.startswith(self.prefix + "_"):
            raise ValueError("answer prefix does not match the prompt format")
        parts = tuple(answer.split("_")[1:] if self.prefix else answer.split("_"))
        if len(parts) != 4 or any(not part for part in parts):
            raise ValueError("answer must contain exactly four parts")
        return canonical_parts(parts)  # type: ignore[arg-type]

    def extract_answer(self, text: str) -> tuple[str | None, str]:
        """Read the last marked answer line. Earlier mentions in the reasoning are ignored."""
        finals = self.line_re.findall(str(text))
        if not finals:
            return None, "missing_answer"
        last = finals[-1].rstrip(",.])}*`")
        if self.answer_re.fullmatch(last):
            return last, "repeated_final" if len(finals) > 1 else "ok"
        return None, "invalid_final"

    def evaluate(self, text: str) -> EvalResult:
        submitted, status = self.extract_answer(text)
        if submitted is None:
            return EvalResult(None, False, status, None, None, None, False, False)
        try:
            canon = self.canonical_answer(submitted)
        except ValueError:
            return EvalResult(None, False, "invalid_answer", submitted, None, None, False, False)

        canon_str = (self.prefix + "_" if self.prefix else "") + "_".join(canon)
        if any(part not in self.item_index for part in canon):
            return EvalResult(None, False, "unknown_part", submitted, canon_str, None, True, False)

        total_attr = DEFAULT_BASE_ATTR + sum(self.attrs[part] for part in canon)
        if total_attr not in self.allowed_attrs:
            return EvalResult(None, False, "invalid_attr", submitted, canon_str, total_attr, True, False)

        score = self.scores.get(self._key(canon))
        if score is None:
            return EvalResult(None, False, "not_in_table", submitted, canon_str, total_attr, True, True)
        return EvalResult(score, True, status, submitted, canon_str, total_attr, True, True)


@dataclass(frozen=True)
class Score:
    strict_score: float
    training_reward: float
    valid: bool
    status: str
    canonical_answer: str | None


class SingleTurnTask:
    """One prompt, one lookup table. Group scoring applies duplicate decay after every rollout returns."""

    def __init__(self, data_dir: str | Path, *, format_bonus: float = 0.02, charge_bonus: float = 0.03,
                 duplicate_decay: float = 0.99, duplicate_mode: str = "sequential") -> None:
        if duplicate_mode not in {"sequential", "all"}:
            raise ValueError(f"duplicate_mode must be 'sequential' or 'all', got {duplicate_mode!r}")
        self.data_dir = Path(data_dir)
        self.prompt_text = self.read_prompt()
        self.table = ScoreTable(_find_item_table(self.data_dir), _find_score_table(self.data_dir), self.prompt_text)
        self.format_bonus = float(format_bonus)
        self.charge_bonus = float(charge_bonus)
        self.duplicate_decay = float(duplicate_decay)
        self.duplicate_mode = duplicate_mode

    def read_prompt(self) -> str:
        """Read the single task prompt from ``data_dir``."""
        return _find_prompt(self.data_dir).read_text(encoding="utf-8").strip()

    def parse_answer(self, text: str) -> EvalResult:
        """Parse one model response and look up its table score. Invalid answers stay invalid."""
        return self.table.evaluate(text)

    def reward(self, parsed: EvalResult, n_tokens: int, *, duplicate: float = 1.0, max_tokens: int,
               overlong_buffer: int, overlong_max_penalty: float) -> Score:
        """Turn one parsed answer into the strict score and the training reward."""
        strict_score = float(parsed.score) if parsed.valid and parsed.score is not None else 0.0
        norm_score = strict_score / self.table.max_score if strict_score > 0 else 0.0
        shaping = 0.0
        if parsed.format_ok:
            shaping += self.format_bonus
        if parsed.attr_ok:
            shaping += self.charge_bonus
        penalty = overlong_soft_penalty(
            n_tokens, max_tokens=max_tokens, buffer_tokens=overlong_buffer, max_penalty=overlong_max_penalty
        )
        training_reward = (norm_score * duplicate + shaping - penalty) if parsed.valid else (shaping - penalty)
        return Score(strict_score, float(training_reward), parsed.valid, parsed.status, parsed.canonical_str)

    def score_texts(self, texts: list[str], response_lengths: list[int], *, max_tokens: int,
                    overlong_buffer: int, overlong_max_penalty: float) -> list[Score]:
        parsed = [self.parse_answer(text) for text in texts]
        seen_counts: Counter[str] = Counter()
        copy_counts: Counter[str] = Counter(
            item.canonical_str
            for item in parsed
            if item.valid and item.canonical_str is not None
        )
        scores: list[Score] = []
        for item, n_tokens in zip(parsed, response_lengths, strict=True):
            duplicate = 1.0
            if item.valid and item.canonical_str is not None:
                if self.duplicate_mode == "all":
                    copies = copy_counts[item.canonical_str]
                    if self.duplicate_decay < 1.0 and copies > 1:
                        duplicate = self.duplicate_decay ** (copies - 1)
                else:
                    occ = seen_counts[item.canonical_str]
                    seen_counts[item.canonical_str] += 1
                    if self.duplicate_decay < 1.0 and occ > 0:
                        duplicate = self.duplicate_decay ** occ
            scores.append(self.reward(
                item, n_tokens, duplicate=duplicate, max_tokens=max_tokens,
                overlong_buffer=overlong_buffer, overlong_max_penalty=overlong_max_penalty,
            ))
        return scores

    def summarize(self, scores: list[Score]) -> dict[str, float]:
        valid_scores = [score.strict_score for score in scores if score.valid]
        unique = {score.canonical_answer for score in scores if score.valid and score.canonical_answer}
        count = max(len(scores), 1)
        return {
            "task/strict_mean_score": sum(score.strict_score for score in scores) / count,
            "task/valid_only_mean_score": (sum(valid_scores) / len(valid_scores)) if valid_scores else 0.0,
            "task/best_score": max(valid_scores) if valid_scores else 0.0,
            "task/valid_rate": len(valid_scores) / count,
            "task/unique_valid_count": float(len(unique)),
        }
