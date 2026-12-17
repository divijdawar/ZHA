"""Model adapters bridging HuggingFace backbones into core ZHA."""

from .base import (
    BackboneFingerprint,
    MultiLayerMetrics,
    MultiLayerReferenceTrainer,
    RouterBundle,
    ZHACache,
    reorder_tree_state,
    repeat_tree_state,
)
from .qwen3 import (
    DEFAULT_QWEN3_MODEL_ID,
    DEFAULT_QWEN3_PRESET,
    QWEN3_4B_FINGERPRINT,
    QWEN3_4B_GENERATION_DEFAULTS,
    QWEN3_4B_MAX_POSITION_EMBEDDINGS,
    QWEN3_4B_MODEL_ID,
    QWEN3_PRESETS,
    Qwen3Adapter,
    ZHAQwen3Attention,
    apply_rotary_pos_emb,
    get_qwen3_preset,
    make_qwen3_rotate_queries,
    rotate_half,
)

__all__ = [
    "BackboneFingerprint",
    "MultiLayerMetrics",
    "MultiLayerReferenceTrainer",
    "RouterBundle",
    "ZHACache",
    "reorder_tree_state",
    "repeat_tree_state",
    "DEFAULT_QWEN3_MODEL_ID",
    "DEFAULT_QWEN3_PRESET",
    "QWEN3_4B_FINGERPRINT",
    "QWEN3_4B_GENERATION_DEFAULTS",
    "QWEN3_4B_MAX_POSITION_EMBEDDINGS",
    "QWEN3_4B_MODEL_ID",
    "QWEN3_PRESETS",
    "Qwen3Adapter",
    "ZHAQwen3Attention",
    "apply_rotary_pos_emb",
    "get_qwen3_preset",
    "make_qwen3_rotate_queries",
    "rotate_half",
]
