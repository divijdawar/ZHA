"""Paper-correlated mid-training data pipeline for ZHA distillation (arXiv:2610.42112v2)."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
import hashlib
import re
from typing import Any

import torch
from torch import Tensor

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
_FORMAT_COLUMNS: dict[str, tuple[str, ...]] = {
    "text": ("text",),
    "problem_solution": ("problem", "generated_solution"),
    "question_response": ("question", "response"),
}

@dataclass(frozen=True)
class DatasetSource:
    """Configuration for one streaming HuggingFace corpus in a token-weighted mix."""

    name: str
    repo_id: str
    config_name: str | None
    train_split: str
    val_split: str | None
    weight: float
    format_kind: str = "text"
    val_hash_mod: int = 100
    val_hash_bucket: int = 0

    def __post_init__(self) -> None:
        if not self.name or not self.repo_id or not self.train_split or self.weight <= 0:
            raise ValueError("name, repo_id, train_split must be non-empty and weight positive")
        if self.format_kind not in _FORMAT_COLUMNS:
            raise ValueError(f"unsupported format_kind: {self.format_kind!r}")
        if self.val_hash_mod < 2 or not 0 <= self.val_hash_bucket < self.val_hash_mod:
            raise ValueError("invalid val_hash_mod or val_hash_bucket")

DEFAULT_MIDTRAINING_SOURCES: tuple[DatasetSource, ...] = (
    DatasetSource("fineweb_edu", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", None, 0.35, "text"),
    DatasetSource("pg19", "emozilla/pg19", None, "train", "validation", 0.25, "text"),
    DatasetSource("openmath", "nvidia/OpenMathReasoning", None, "cot", None, 0.20, "problem_solution"),
    DatasetSource("rstar_coder", "microsoft/rStar-Coder", "synthetic_sft", "train", None, 0.20, "question_response"),
)

def strip_thinking_blocks(text: str) -> str:
    """Remove <think>...</think> blocks for non-thinking backbones like Qwen3-4B-Instruct-2507."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    return cleaned if cleaned else text.replace("<think>", "").replace("</think>", "").strip()

def format_example(
    record: dict[str, Any],
    source: DatasetSource,
    *,
    strip_think_tags: bool = True,
    tokenizer: Any | None = None,
) -> str:
    """Format one raw dataset row into training text for the target backbone."""
    cols = _FORMAT_COLUMNS[source.format_kind]
    if len(cols) == 1:
        text = str(record.get(cols[0]) or "").strip()
        return strip_thinking_blocks(text) if strip_think_tags else text
    prompt = str(record.get(cols[0]) or "").strip()
    answer = str(record.get(cols[1]) or "").strip()
    if strip_think_tags:
        answer = strip_thinking_blocks(answer)
    if not prompt or not answer:
        return ""
    if tokenizer is not None and getattr(tokenizer, "chat_template", None) and hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}],
                tokenize=False,
                add_generation_prompt=False,
            )
        except Exception:
            pass
    return f"Problem:\n{prompt}\n\nSolution:\n{answer}"

def is_holdout_document(text: str, source: DatasetSource) -> bool:
    """Deterministic document-level split assignment before windowing."""
    digest = hashlib.sha256(f"{source.name}:{text[:4096]}".encode("utf-8", errors="ignore")).digest()
    return int.from_bytes(digest[:8], "big") % source.val_hash_mod == source.val_hash_bucket

def iter_document_windows(token_ids: list[int], *, max_seq_len: int, min_seq_len: int) -> Iterator[list[int]]:
    """Slice one tokenized document into non-overlapping windows without cross-doc mixing."""
    if max_seq_len < 2 or min_seq_len < 2 or min_seq_len > max_seq_len:
        raise ValueError("require 2 <= min_seq_len <= max_seq_len")
    for start in range(0, len(token_ids), max_seq_len):
        window = token_ids[start : start + max_seq_len]
        if len(window) >= min_seq_len:
            yield window

def _open_hf_stream(source: DatasetSource, split: str, *, seed: int, shuffle_buffer: int) -> Iterable[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ImportError("the 'datasets' package is required for HuggingFace streaming") from error
    hf_split = source.val_split if (split == "validation" and source.val_split is not None) else source.train_split
    ds = load_dataset(source.repo_id, source.config_name, split=hf_split, streaming=True)
    return ds.shuffle(seed=seed, buffer_size=shuffle_buffer) if (split == "train" and shuffle_buffer > 0) else ds

class TokenWeightedMixtureStream:
    """Deterministic, resumable token-deficit mixer over multiple document streams."""

    def __init__(
        self,
        sources: tuple[DatasetSource, ...],
        *,
        split: str,
        tokenizer: Any,
        max_seq_len: int,
        min_seq_len: int,
        strip_think_tags: bool = True,
        seed: int = 0,
        shuffle_buffer: int = 1000,
        stream_factory: Callable[[DatasetSource, str, int, int], Iterable[dict[str, Any]]] | None = None,
    ) -> None:
        if split not in ("train", "validation") or not sources:
            raise ValueError("split must be 'train' or 'validation' and sources must be non-empty")
        total_weight = sum(s.weight for s in sources)
        self.sources = sources
        self.weights = {s.name: s.weight / total_weight for s in sources}
        self.split = split
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        self.strip_think_tags = strip_think_tags
        self.seed = seed
        self.shuffle_buffer = shuffle_buffer
        self._stream_factory = stream_factory
        self._iterators: dict[str, Iterator[dict[str, Any]]] = {}
        self._pending_windows: dict[str, list[list[int]]] = {s.name: [] for s in sources}
        self.docs_seen: dict[str, int] = {s.name: 0 for s in sources}
        self.emitted_tokens: dict[str, int] = {s.name: 0 for s in sources}
        self._exhausted: set[str] = set()
        self._init_iterators()

    def _init_iterators(self) -> None:
        self._iterators = {}
        for idx, source in enumerate(self.sources):
            src_seed = self.seed + 1009 * idx
            iterable = (
                self._stream_factory(source, self.split, src_seed, self.shuffle_buffer)
                if self._stream_factory is not None
                else _open_hf_stream(source, self.split, seed=src_seed, shuffle_buffer=self.shuffle_buffer)
            )
            self._iterators[source.name] = iter(iterable)

    def _next_window_from_source(self, source: DatasetSource) -> list[int] | None:
        queue = self._pending_windows[source.name]
        if queue:
            return queue.pop(0)
        iterator = self._iterators[source.name]
        while True:
            try:
                record = next(iterator)
            except StopIteration:
                self._exhausted.add(source.name)
                return None
            self.docs_seen[source.name] += 1
            text = format_example(record, source, strip_think_tags=self.strip_think_tags, tokenizer=self.tokenizer)
            if not text:
                continue
            if source.val_split is None and (self.split == "validation") != is_holdout_document(text, source):
                continue
            encoded = self.tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)
            ids = [int(tok) for tok in (encoded["input_ids"] if isinstance(encoded, dict) else encoded)]
            windows = list(iter_document_windows(ids, max_seq_len=self.max_seq_len, min_seq_len=self.min_seq_len))
            if windows:
                queue.extend(windows[1:])
                return windows[0]

    def next_window(self) -> tuple[str, list[int]]:
        """Return (source_name, token_ids) for the source furthest below its target token share."""
        while True:
            active = [s for s in self.sources if s.name not in self._exhausted]
            if not active:
                raise StopIteration("all dataset sources are exhausted")
            total = sum(self.emitted_tokens[s.name] for s in active)
            chosen = active[0] if total == 0 else max(
                active, key=lambda s: self.weights[s.name] - (self.emitted_tokens[s.name] / total),
            )
            window = self._next_window_from_source(chosen)
            if window is not None:
                self.emitted_tokens[chosen.name] += len(window)
                return chosen.name, window

    def state_dict(self) -> dict[str, Any]:
        return {
            "docs_seen": dict(self.docs_seen),
            "emitted_tokens": dict(self.emitted_tokens),
            "pending_windows": {k: [list(w) for w in v] for k, v in self._pending_windows.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        target_docs = state["docs_seen"]
        self._exhausted.clear()
        self._init_iterators()
        for source in self.sources:
            iterator = self._iterators[source.name]
            skipped = 0
            for _ in range(int(target_docs.get(source.name, 0))):
                try:
                    next(iterator)
                    skipped += 1
                except StopIteration:
                    self._exhausted.add(source.name)
                    break
            self.docs_seen[source.name] = skipped
            self.emitted_tokens[source.name] = int(state["emitted_tokens"].get(source.name, 0))
            self._pending_windows[source.name] = [
                list(w) for w in state.get("pending_windows", {}).get(source.name, [])
            ]

class SyntheticDocumentStream:
    """Deterministic local token stream for fast GPU smoke tests without network access."""

    def __init__(self, *, vocab_size: int, max_seq_len: int, min_seq_len: int, seed: int = 0) -> None:
        if vocab_size < 2 or min_seq_len < 2 or min_seq_len > max_seq_len:
            raise ValueError("invalid vocab_size or sequence length bounds")
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.min_seq_len = min_seq_len
        self.seed = seed
        self.counter = 0
        self.emitted_tokens = {"synthetic": 0}

    def next_window(self) -> tuple[str, list[int]]:
        gen = torch.Generator(device="cpu").manual_seed(self.seed + self.counter * 7919)
        length = (
            self.max_seq_len
            if self.min_seq_len == self.max_seq_len
            else int(torch.randint(self.min_seq_len, self.max_seq_len + 1, (1,), generator=gen).item())
        )
        tokens = torch.randint(0, self.vocab_size, (length,), generator=gen).tolist()
        self.counter += 1
        self.emitted_tokens["synthetic"] += length
        return "synthetic", tokens

    def state_dict(self) -> dict[str, Any]:
        return {"counter": self.counter, "emitted_tokens": dict(self.emitted_tokens)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.counter = int(state["counter"])
        self.emitted_tokens = dict(state["emitted_tokens"])

def _pack_rows_to_microbatch(
    windows: list[list[int]],
    *,
    pad_token_id: int,
    device: torch.device | str,
) -> dict[str, Tensor | None]:
    max_len = max(len(w) for w in windows)
    all_equal = all(len(w) == max_len for w in windows)
    input_ids = torch.full((len(windows), max_len), pad_token_id, dtype=torch.long)
    mask = None if all_equal else torch.zeros((len(windows), max_len), dtype=torch.long)
    for row, tokens in enumerate(windows):
        input_ids[row, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        if mask is not None:
            mask[row, : len(tokens)] = 1
    lengths = None if all_equal else torch.tensor([len(tokens) for tokens in windows], dtype=torch.int64)
    return {
        "input_ids": input_ids.to(device=device),
        "attention_mask": mask.to(device=device) if mask is not None else None,
        "lengths": lengths,
    }

def collect_update_microbatches(
    stream: TokenWeightedMixtureStream | SyntheticDocumentStream,
    *,
    tokens_per_update: int,
    microbatch_size: int,
    pad_token_id: int,
    device: torch.device | str,
    max_tokens_per_microbatch: int | None = None,
) -> tuple[list[dict[str, Tensor | None]], int, dict[str, int]]:
    """Collect document windows up to tokens_per_update and bucket into microbatches."""
    if tokens_per_update < 1 or microbatch_size < 1:
        raise ValueError("tokens_per_update and microbatch_size must be positive")
    if max_tokens_per_microbatch is not None and max_tokens_per_microbatch < 1:
        raise ValueError("max_tokens_per_microbatch must be positive when provided")
    windows: list[list[int]] = []
    source_counts: dict[str, int] = {}
    valid_tokens = 0
    while valid_tokens < tokens_per_update:
        try:
            source_name, tokens = stream.next_window()
        except StopIteration:
            break
        windows.append(tokens)
        valid_tokens += len(tokens)
        source_counts[source_name] = source_counts.get(source_name, 0) + len(tokens)
    if not windows:
        raise StopIteration("no document windows remaining in stream")
    if max_tokens_per_microbatch is not None:
        windows.sort(key=len, reverse=True)
        grouped: list[list[list[int]]] = []
        current: list[list[int]] = []
        for window in windows:
            if current and (
                (len(current) + 1) * len(current[0]) > max_tokens_per_microbatch
                or len(current[0]) * 2 > len(window) * 3
            ):
                grouped.append(current)
                current = [window]
            else:
                current.append(window)
        if current:
            grouped.append(current)
    else:
        if microbatch_size > 1:
            windows.sort(key=len, reverse=True)
        grouped = [windows[s : s + microbatch_size] for s in range(0, len(windows), microbatch_size)]
    microbatches = [
        _pack_rows_to_microbatch(bucket, pad_token_id=pad_token_id, device=device)
        for bucket in grouped
    ]
    return microbatches, valid_tokens, source_counts

def describe_sources(sources: tuple[DatasetSource, ...]) -> list[dict[str, Any]]:
    return [asdict(source) for source in sources]
