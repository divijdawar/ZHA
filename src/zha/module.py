import torch
from torch import Tensor, nn

from .attention import sparse_attention
from .config import ZHAConfig
from .routing import Selection, route
from .tree import RotateQueries, TreeState, append_decode_tree, prefill

class ZHA(nn.Module):
    """Own learned references; callers own request trees and the original KV cache.

    Q/K must already have native normalization and positional encoding. Pass the
    model's reference-rotation callback for RoPE, consistently across tree calls.
    Rebuild trees after updating references, loading weights, or moving devices.
    Keep references in FP32/FP64, including when the backbone uses BF16.
    Forward's discrete routing does not train references; build_tree preserves
    their gradients for a separate distillation objective. Tile long prefill
    queries to bound packed-selection storage.
    """

    def __init__(
        self,
        config: ZHAConfig | None = None,
        *,
        kv_heads: int,
        head_dim: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if config is not None and not isinstance(config, ZHAConfig):
            raise TypeError("config must be a ZHAConfig")
        for name, value in (("kv_heads", kv_heads), ("head_dim", head_dim)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("reference dtype must be float32 or float64")
        self.config = config if config is not None else ZHAConfig()
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.reference_queries = nn.Parameter(torch.randn(kv_heads, self.config.num_references, head_dim, device=device, dtype=dtype))

    def _validate_keys(self, keys: Tensor) -> None:
        if keys.ndim != 4 or keys.shape[1] != self.kv_heads or keys.shape[-1] != self.head_dim:
            raise ValueError("keys must have shape [B, configured Hkv, T, configured D]")
        if not keys.is_floating_point() or keys.device != self.reference_queries.device:
            raise ValueError("keys must be floating point on the reference parameter device")
        if self.reference_queries.dtype not in (torch.float32, torch.float64):
            raise ValueError("keep ZHA reference parameters in float32 or float64")

    def _validate_tree(self, state: TreeState) -> None:
        if not state.pending or state.sequence_length < 1 or state.sink_index != 0:
            raise ValueError("state must be an initialized ZHA tree with sink index 0")
        if state.chunk_size != self.config.chunk_size or state.max_depth != self.config.depth:
            raise ValueError("tree geometry must match this ZHA configuration")
        self._validate_keys(state.pending[0].keys.squeeze(3))
        if any(level.keys.shape[3] != self.config.num_references for level in state.levels):
            raise ValueError("tree reference count must match this ZHA configuration")
        dtype = torch.float64 if torch.float64 in (state.pending[0].keys.dtype, self.reference_queries.dtype) else torch.float32
        if state.pending[0].biases.dtype != dtype:
            raise ValueError("tree accumulation dtype changed; rebuild the tree")

    def build_tree(
        self,
        keys: Tensor,
        positions: Tensor | None = None,
        *,
        rotate_queries: RotateQueries | None = None,
    ) -> TreeState:
        """Build a differentiable tree from [B, Hkv, T, D] native keys."""
        self._validate_keys(keys)
        return prefill(
            keys, self.reference_queries, self.config.chunk_size,
            self.config.depth, positions, rotate_queries,
        )

    def append_tree(
        self,
        state: TreeState,
        new_keys: Tensor,
        positions: Tensor,
        *,
        rotate_queries: RotateQueries | None = None,
    ) -> TreeState:
        """Return a new tree after one token; caller separately appends raw K/V."""
        self._validate_tree(state)
        self._validate_keys(new_keys)
        return append_decode_tree(state, new_keys, self.reference_queries, positions, rotate_queries)

    def route(
        self,
        queries: Tensor,
        state: TreeState,
        query_indices: Tensor,
        *,
        head_to_kv: Tensor | None = None,
        p: float | None = None,
    ) -> Selection:
        """Select causal tokens using inclusive logical cache indices [Q] or [B, Q]."""
        self._validate_tree(state)
        threshold = self.config.p if p is None else p
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
            raise ValueError("p must satisfy 0 < p <= 1")
        return route(queries, state, query_indices, threshold, head_to_kv)

    def forward(
        self,
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        state: TreeState,
        query_indices: Tensor,
        *,
        head_to_kv: Tensor | None = None,
        p: float | None = None,
    ) -> Tensor:
        """Return [B, Hq, Q, Dv] attention over selected original K/V tokens.

        keys/values must contain the complete cache represented by state.
        max_gather_bytes bounds each row's accumulation-dtype K/V payload;
        an oversized row raises. Autograd saved tensors and routing storage
        have additional memory costs.
        """
        self._validate_tree(state)
        self._validate_keys(keys)
        if keys.shape[0] != state.pending[0].keys.shape[0]:
            raise ValueError("KV cache batch size must match the tree batch size")
        if keys.shape[2] != state.sequence_length:
            raise ValueError("KV cache length must match the tree sequence length")
        if values.ndim != 4 or values.shape[:3] != keys.shape[:3] or values.shape[-1] < 1:
            raise ValueError("values must have shape [B, Hkv, T, Dv] matching keys")
        if not values.is_floating_point() or values.device != keys.device:
            raise ValueError("values must be floating point on the keys device")
        selection = self.route(queries, state, query_indices, head_to_kv=head_to_kv, p=p)
        element_bytes = 8 if any(t.dtype == torch.float64 for t in (queries, keys, values)) else 4
        largest_row = int(selection.row_offsets.diff().max().item())
        payload = largest_row * (keys.shape[-1] + values.shape[-1]) * element_bytes
        if payload > self.config.max_gather_bytes:
            raise ValueError("a selected row exceeds max_gather_bytes; increase the payload budget")
        return sparse_attention(queries, keys, values, selection, head_to_kv)
