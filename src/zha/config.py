from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class ZHAConfig:
    """Tree geometry, routing threshold, and execution settings.

    p=1 disables pruning. The reference backend is currently the only option.
    Workspace settings are consumed by execution wrappers; low-level tensor
    functions continue to receive their arguments explicitly.
    max_gather_bytes describes the gathered K/V payload budget per device.
    """

    chunk_size: int = 256
    depth: int = 1
    num_references: int = 16
    p: float = 0.95
    backend: str = "reference"
    # Maximum per-row K/V payload in accumulation dtype; oversized rows raise.
    max_gather_bytes: int = 512 * 1024 ** 2

    def __post_init__(self) -> None:
        for name, minimum in (
            ("chunk_size", 2),
            ("depth", 1),
            ("num_references", 1),
            ("max_gather_bytes", 1),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if isinstance(self.p, bool) or not isinstance(self.p, (int, float)) or not 0 < self.p <= 1:
            raise ValueError("p must satisfy 0 < p <= 1")
        if self.backend != "reference":
            raise ValueError("only the reference backend is currently implemented")

@dataclass(frozen=True)
class TrainingConfig:
    """Optimizer and tiling settings for reference-query distillation."""

    steps: int = 100
    warmup_steps: int = 20
    learning_rate: float = 0.032
    decay_fraction: float = 0.2
    final_lr_ratio: float = 0.01
    grad_clip: float = 1.0
    query_tile_size: int = 64
    key_tile_size: int = 2048
    node_tile_size: int = 256

    def __post_init__(self) -> None:
        for name, minimum in (
            ("steps", 1), ("warmup_steps", 0), ("query_tile_size", 1), ("key_tile_size", 1), ("node_tile_size", 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        for name in ("learning_rate", "decay_fraction", "final_lr_ratio", "grad_clip"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0 or self.grad_clip <= 0:
            raise ValueError("learning_rate and grad_clip must be positive")
        if not 0 <= self.decay_fraction <= 1 or not 0 < self.final_lr_ratio <= 1:
            raise ValueError("require 0 <= decay_fraction <= 1 and 0 < final_lr_ratio <= 1")
        if self.warmup_steps + int(self.steps * self.decay_fraction) > self.steps:
            raise ValueError("warmup and decay must fit in steps")
