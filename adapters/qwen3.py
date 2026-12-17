"""ZHA model adapter for Qwen3 backbones, defaulting to Qwen/Qwen3-4B-Instruct-2507."""

from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import Tensor, nn

from zha.config import ZHAConfig
from zha.module import ZHA
from zha.train import AttentionBatch, DistillationMetrics, eligibility_counts
from zha.tree import RotateQueries

from .base import (
    BackboneFingerprint,
    BaseModelAdapter,
    MultiLayerMetrics,
    MultiLayerReferenceTrainer,
    RouterBundle,
    ZHACacheBase,
)

QWEN3_4B_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
QWEN3_8B_MODEL_ID = "Qwen/Qwen3-8B"
DEFAULT_QWEN3_MODEL_ID = QWEN3_4B_MODEL_ID
DEFAULT_QWEN3_PRESET = "qwen3_4b_wide"
QWEN3_4B_MAX_POSITION_EMBEDDINGS = 262_144
QWEN3_4B_GENERATION_DEFAULTS: dict[str, Any] = {
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
}

QWEN3_4B_FINGERPRINT = BackboneFingerprint(
    model_type="qwen3",
    num_layers=36,
    layer_indices=tuple(range(36)),
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    hidden_size=2560,
    rope_theta=5_000_000.0,
    model_name_or_path=QWEN3_4B_MODEL_ID,
)

QWEN3_8B_FINGERPRINT = BackboneFingerprint(
    model_type="qwen3",
    num_layers=36,
    layer_indices=tuple(range(36)),
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    hidden_size=4096,
    rope_theta=1_000_000.0,
    model_name_or_path=QWEN3_8B_MODEL_ID,
)

QWEN3_PRESETS: dict[str, ZHAConfig] = {
    "qwen3_4b_wide": ZHAConfig(chunk_size=256, depth=1, num_references=16, p=0.95),
    "qwen3_4b_deep": ZHAConfig(chunk_size=4, depth=6, num_references=16, p=0.95),
    "qwen3_8b_wide": ZHAConfig(chunk_size=256, depth=1, num_references=16, p=0.95),
    "qwen3_8b_deep": ZHAConfig(chunk_size=4, depth=6, num_references=16, p=0.95),
}

def get_qwen3_preset(name: str = DEFAULT_QWEN3_PRESET) -> ZHAConfig:
    """Return a named ZHAConfig preset (defaults to qwen3_4b_wide)."""
    if name not in QWEN3_PRESETS:
        valid = ", ".join(sorted(QWEN3_PRESETS))
        raise ValueError(f"unknown Qwen3 preset {name!r}; expected one of: {valid}")
    return QWEN3_PRESETS[name]

def rotate_half(x: Tensor) -> Tensor:
    """Rotate half the hidden dims of the input (exact Qwen3 convention)."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

def apply_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[Tensor, Tensor]:
    """Apply Qwen3 rotary embeddings to [B, H, T, D] queries and keys."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def _module_device(module: nn.Module) -> torch.device | None:
    for tensor in module.parameters():
        return tensor.device
    for tensor in module.buffers():
        return tensor.device
    return None

def make_qwen3_rotate_queries(rotary_emb: nn.Module) -> RotateQueries:
    """Wrap Qwen3's rotary_emb as a differentiable FP32/FP64 RotateQueries callback."""

    def rotate_queries(node_references: Tensor, end_positions: Tensor) -> Tensor:
        batch, _, count, _, dim = node_references.shape
        target_device = node_references.device
        target_dtype = node_references.dtype
        rotary_device = _module_device(rotary_emb)
        call_device = rotary_device if rotary_device is not None else target_device
        dummy = torch.empty((batch, count, dim), device=call_device, dtype=target_dtype)
        pos = end_positions.to(device=call_device)
        with torch.autocast(device_type=call_device.type, enabled=False):
            cos, sin = rotary_emb(dummy, pos)
        cos = cos.to(device=target_device, dtype=target_dtype)[:, None, :, None, :]
        sin = sin.to(device=target_device, dtype=target_dtype)[:, None, :, None, :]
        return (node_references * cos) + (rotate_half(node_references) * sin)

    return rotate_queries

def _extract_rope_theta(config: Any) -> float | None:
    theta = getattr(config, "rope_theta", None)
    if theta is None:
        rope_params = getattr(config, "rope_parameters", None)
        if isinstance(rope_params, dict):
            theta = rope_params.get("rope_theta")
    return float(theta) if theta is not None else None

def _get_qwen3_backbone(model: nn.Module) -> nn.Module:
    backbone = getattr(model, "model", model)
    if not hasattr(backbone, "layers") or not hasattr(backbone, "rotary_emb"):
        raise TypeError("model does not expose Qwen3 backbone attributes 'layers' and 'rotary_emb'")
    return backbone

def _lengths_from_attention_mask(attention_mask: Tensor | None, batch: int, seq_len: int) -> Tensor | None:
    if attention_mask is None:
        return None
    if attention_mask.ndim != 2 or attention_mask.shape != (batch, seq_len):
        raise ValueError(f"attention_mask must have shape [{batch}, {seq_len}]")
    mask = attention_mask.to(dtype=torch.int64)
    if ((mask != 0) & (mask != 1)).any():
        raise ValueError("attention_mask must contain only 0 and 1 values")
    lengths = mask.sum(dim=1)
    positions = torch.arange(seq_len, device=mask.device).unsqueeze(0)
    expected = (positions < lengths.unsqueeze(1)).to(dtype=torch.int64)
    if not torch.equal(mask, expected):
        raise ValueError("attention_mask must be right-padded with contiguous valid prefixes starting at index 0")
    return lengths

class ZHAQwen3Cache(ZHACacheBase):
    """Request-owned KV and ZHA tree cache compatible with Qwen3 generation."""

    def __init__(self, num_layers: int) -> None:
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        super().__init__(tuple(range(num_layers)))

class ZHAQwen3Attention(nn.Module):
    """Drop-in Qwen3Attention wrapper preserving native projections, QK-norm, and RoPE."""

    def __init__(
        self,
        native_attn: nn.Module,
        zha: ZHA,
        rotate_queries: RotateQueries,
        *,
        query_tile_size: int = 32,
        p: float | None = None,
    ) -> None:
        super().__init__()
        if isinstance(query_tile_size, bool) or not isinstance(query_tile_size, int) or query_tile_size < 1:
            raise ValueError("query_tile_size must be a positive integer")
        if p is not None and (isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 < p <= 1):
            raise ValueError("p must satisfy 0 < p <= 1")
        self.native_attn = native_attn
        self.zha = zha
        self.rotate_queries = rotate_queries
        self.query_tile_size = query_tile_size
        self.p = p
        self.layer_idx: int = int(native_attn.layer_idx)
        self.head_dim: int = int(native_attn.head_dim)
        # Expose projection/norm modules directly for inspection and compatibility.
        self.q_proj = native_attn.q_proj
        self.k_proj = native_attn.k_proj
        self.v_proj = native_attn.v_proj
        self.o_proj = native_attn.o_proj
        self.q_norm = native_attn.q_norm
        self.k_norm = native_attn.k_norm

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None = None,
        past_key_values: ZHAQwen3Cache | None = None,
        cache_position: Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor | None]:
        del attention_mask
        if kwargs.get("output_attentions", False):
            raise NotImplementedError("ZHAQwen3Attention does not materialize dense attention weights")
        legacy_cache = kwargs.pop("past_key_value", None)
        if past_key_values is None:
            past_key_values = legacy_cache
        elif legacy_cache is not None and legacy_cache is not past_key_values:
            raise ValueError("received conflicting past_key_values and past_key_value arguments")
        if past_key_values is not None and not isinstance(past_key_values, ZHAQwen3Cache):
            raise TypeError(
                "ZHAQwen3Attention requires a ZHAQwen3Cache instance from adapter.create_cache(model)"
            )

        input_shape = hidden_states.shape[:-1]
        batch_size, query_len = input_shape
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        past_len = past_key_values.get_seq_length(self.layer_idx) if past_key_values is not None else 0
        query_indices = torch.arange(past_len, past_len + query_len, device=query_states.device, dtype=torch.long)

        position_ids = kwargs.get("position_ids")
        if position_ids is not None and position_ids.shape in ((batch_size, query_len), (query_len,)):
            key_positions = position_ids.to(device=key_states.device, dtype=torch.long)
        elif cache_position is not None and cache_position.shape == (query_len,):
            key_positions = cache_position.to(device=key_states.device, dtype=torch.long)
        else:
            key_positions = query_indices

        if past_key_values is not None:
            all_keys, all_values = past_key_values.update(key_states, value_states, self.layer_idx)
            tree = past_key_values.update_tree(
                self.layer_idx,
                self.zha,
                key_states,
                key_positions,
                rotate_queries=self.rotate_queries,
            )
        else:
            all_keys, all_values = key_states, value_states
            tree = self.zha.build_tree(key_states, key_positions, rotate_queries=self.rotate_queries)

        if query_len <= self.query_tile_size:
            attn_output = self.zha(
                query_states,
                all_keys,
                all_values,
                tree,
                query_indices,
                p=self.p,
            )
        else:
            tiles: list[Tensor] = []
            for start in range(0, query_len, self.query_tile_size):
                end = min(start + self.query_tile_size, query_len)
                tile_out = self.zha(
                    query_states[:, :, start:end],
                    all_keys,
                    all_values,
                    tree,
                    query_indices[start:end],
                    p=self.p,
                )
                tiles.append(tile_out)
            attn_output = torch.cat(tiles, dim=2)

        attn_output = attn_output.to(dtype=hidden_states.dtype)
        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None

class Qwen3Adapter(BaseModelAdapter):
    """Adapter for Qwen3-4B-Instruct-2507 (default) and compatible Qwen3 backbones."""

    @staticmethod
    def load_pretrained(
        model_id: str = DEFAULT_QWEN3_MODEL_ID,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device_map: str | dict[str, Any] | None = "auto",
        attn_implementation: str = "sdpa",
        **kwargs: Any,
    ) -> nn.Module:
        """Load a frozen Qwen3 causal LM via transformers (lazy import)."""
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as error:
            raise ImportError(
                "transformers is required to load pretrained Qwen3 weights; install transformers first"
            ) from error
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map=device_map,
            attn_implementation=attn_implementation,
            **kwargs,
        )
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        return model

    @staticmethod
    def load_tokenizer(model_id: str = DEFAULT_QWEN3_MODEL_ID, **kwargs: Any) -> Any:
        """Load the model's matching tokenizer via transformers (lazy import)."""
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise ImportError(
                "transformers is required to load Qwen3 tokenizers; install transformers first"
            ) from error
        return AutoTokenizer.from_pretrained(model_id, **kwargs)

    def fingerprint(self, model: nn.Module) -> BackboneFingerprint:
        config = getattr(model, "config", None)
        if config is None:
            raise TypeError("model must expose a HuggingFace-style config attribute")
        model_type = getattr(config, "model_type", None)
        if model_type != "qwen3":
            raise ValueError(f"expected model_type 'qwen3', got {model_type!r}")
        backbone = _get_qwen3_backbone(model)
        num_layers = int(config.num_hidden_layers)
        if len(backbone.layers) != num_layers:
            raise ValueError(
                f"model.config.num_hidden_layers ({num_layers}) does not match "
                f"len(backbone.layers) ({len(backbone.layers)})"
            )
        head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
        return BackboneFingerprint(
            model_type="qwen3",
            num_layers=num_layers,
            layer_indices=tuple(range(num_layers)),
            num_attention_heads=int(config.num_attention_heads),
            num_key_value_heads=int(config.num_key_value_heads),
            head_dim=head_dim,
            hidden_size=int(config.hidden_size),
            rope_theta=_extract_rope_theta(config),
            model_name_or_path=getattr(config, "_name_or_path", None) or None,
        )

    def make_rotate_queries(self, model: nn.Module, layer_idx: int = 0) -> RotateQueries:
        del layer_idx
        backbone = _get_qwen3_backbone(model)
        return make_qwen3_rotate_queries(backbone.rotary_emb)

    def create_bundle(
        self,
        model: nn.Module,
        config: ZHAConfig,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> RouterBundle:
        fp = self.fingerprint(model)
        backbone = _get_qwen3_backbone(model)
        devices: dict[int, torch.device] = {}
        for idx in fp.layer_indices:
            attn = backbone.layers[idx].self_attn
            device = _module_device(attn)
            if device is not None:
                devices[idx] = device
        return RouterBundle(fp, config, dtype=dtype, devices=devices if devices else None)

    def create_cache(self, model: nn.Module) -> ZHAQwen3Cache:
        fp = self.fingerprint(model)
        return ZHAQwen3Cache(fp.num_layers)

    def install(
        self,
        model: nn.Module,
        bundle: RouterBundle,
        *,
        query_tile_size: int = 32,
        p: float | None = None,
    ) -> nn.Module:
        fp = self.fingerprint(model)
        if not fp.matches(bundle.fingerprint):
            raise ValueError("RouterBundle fingerprint does not match target Qwen3 model")
        backbone = _get_qwen3_backbone(model)
        rotate_queries = self.make_rotate_queries(model)
        for idx in fp.layer_indices:
            layer = backbone.layers[idx]
            current = layer.self_attn
            native = current.native_attn if isinstance(current, ZHAQwen3Attention) else current
            layer.self_attn = ZHAQwen3Attention(
                native,
                bundle.router_for(idx),
                rotate_queries,
                query_tile_size=query_tile_size,
                p=p,
            )
        return model

    def uninstall(self, model: nn.Module) -> nn.Module:
        backbone = _get_qwen3_backbone(model)
        for layer in backbone.layers:
            if isinstance(layer.self_attn, ZHAQwen3Attention):
                layer.self_attn = layer.self_attn.native_attn
        return model

    def _ensure_native_attention(self, model: nn.Module) -> nn.Module:
        backbone = _get_qwen3_backbone(model)
        for idx, layer in enumerate(backbone.layers):
            if isinstance(layer.self_attn, ZHAQwen3Attention):
                raise RuntimeError(
                    f"layer {idx} has ZHAQwen3Attention installed; uninstall ZHA before capturing native Q/K"
                )
        return backbone

    def collect_pre_rope_queries(
        self,
        model: nn.Module,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> dict[int, Tensor]:
        """Collect detached pre-RoPE, post-QK-norm queries [B, Hq, T, D] per layer."""
        fp = self.fingerprint(model)
        backbone = self._ensure_native_attention(model)
        batch_size, seq_len = input_ids.shape
        lengths = _lengths_from_attention_mask(attention_mask, batch_size, seq_len)
        captured: dict[int, Tensor] = {}
        handles: list[Any] = []

        def make_q_hook(layer_idx: int) -> Callable[..., None]:
            def hook(_module: nn.Module, _inputs: Any, output: Tensor) -> None:
                if output.shape != (batch_size, seq_len, fp.num_attention_heads, fp.head_dim):
                    raise ValueError(
                        f"layer {layer_idx} q_norm output shape {tuple(output.shape)} does not match "
                        f"expected {(batch_size, seq_len, fp.num_attention_heads, fp.head_dim)}"
                    )
                q = output.detach().transpose(1, 2).to(device="cpu")
                if lengths is not None:
                    min_len = int(lengths.min().item())
                    if min_len < 1:
                        raise ValueError("all rows must have at least one valid token for query initialization")
                    q = q[:, :, :min_len]
                captured[layer_idx] = q

            return hook

        try:
            for idx in fp.layer_indices:
                attn = backbone.layers[idx].self_attn
                handles.append(attn.q_norm.register_forward_hook(make_q_hook(idx)))
            with torch.no_grad():
                model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
        finally:
            for handle in handles:
                handle.remove()

        if len(captured) != fp.num_layers:
            raise RuntimeError("did not capture pre-RoPE queries for every Qwen3 layer")
        return captured

    def stream_layer_qk(
        self,
        model: nn.Module,
        input_ids: Tensor,
        on_layer_batch: Callable[[int, AttentionBatch], None],
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> None:
        """Run frozen native Qwen3 forward and stream post-RoPE (Q, K) layer-by-layer."""
        fp = self.fingerprint(model)
        backbone = self._ensure_native_attention(model)
        batch_size, seq_len = input_ids.shape
        lengths = _lengths_from_attention_mask(attention_mask, batch_size, seq_len)
        handles: list[Any] = []
        scratch: dict[int, dict[str, Any]] = {}
        visited: set[int] = set()

        def make_pre_hook(layer_idx: int) -> Callable[..., None]:
            def pre_hook(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                pos_emb = kwargs.get("position_embeddings")
                if pos_emb is None and len(args) >= 2:
                    pos_emb = args[1]
                if pos_emb is None:
                    raise RuntimeError(f"layer {layer_idx} self_attn did not receive position_embeddings")
                scratch[layer_idx] = {"pos_emb": pos_emb}

            return pre_hook

        def make_q_hook(layer_idx: int) -> Callable[..., None]:
            def q_hook(_module: nn.Module, _inputs: Any, output: Tensor) -> None:
                if output.shape != (batch_size, seq_len, fp.num_attention_heads, fp.head_dim):
                    raise ValueError(
                        f"layer {layer_idx} q_norm output shape {tuple(output.shape)} does not match "
                        f"expected {(batch_size, seq_len, fp.num_attention_heads, fp.head_dim)}"
                    )
                scratch[layer_idx]["q"] = output.detach().transpose(1, 2)

            return q_hook

        def make_k_hook(layer_idx: int) -> Callable[..., None]:
            def k_hook(_module: nn.Module, _inputs: Any, output: Tensor) -> None:
                if output.shape != (batch_size, seq_len, fp.num_key_value_heads, fp.head_dim):
                    raise ValueError(
                        f"layer {layer_idx} k_norm output shape {tuple(output.shape)} does not match "
                        f"expected {(batch_size, seq_len, fp.num_key_value_heads, fp.head_dim)}"
                    )
                scratch[layer_idx]["k"] = output.detach().transpose(1, 2)

            return k_hook

        def make_post_hook(layer_idx: int) -> Callable[..., None]:
            def post_hook(_module: nn.Module, _args: Any, _output: Any) -> None:
                state = scratch.pop(layer_idx)
                cos, sin = state["pos_emb"]
                q_rot, k_rot = apply_rotary_pos_emb(state["q"], state["k"], cos.detach(), sin.detach())
                # Free pre-RoPE copies before running distillation on this layer.
                state.clear()
                layer_lengths = lengths.to(device=q_rot.device) if lengths is not None else None
                layer_positions = position_ids.to(device=q_rot.device) if position_ids is not None else None
                batch = AttentionBatch(
                    queries=q_rot.detach(),
                    keys=k_rot.detach(),
                    lengths=layer_lengths,
                    positions=layer_positions,
                )
                on_layer_batch(layer_idx, batch)
                visited.add(layer_idx)

            return post_hook

        try:
            for idx in fp.layer_indices:
                attn = backbone.layers[idx].self_attn
                handles.append(attn.register_forward_pre_hook(make_pre_hook(idx), with_kwargs=True))
                handles.append(attn.q_norm.register_forward_hook(make_q_hook(idx)))
                handles.append(attn.k_norm.register_forward_hook(make_k_hook(idx)))
                handles.append(attn.register_forward_hook(make_post_hook(idx)))
            with torch.no_grad():
                model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
        finally:
            scratch.clear()
            for handle in handles:
                handle.remove()

        if len(visited) != fp.num_layers:
            raise RuntimeError("did not stream Q/K for every Qwen3 layer")

    def distill_microbatch(
        self,
        model: nn.Module,
        trainer: MultiLayerReferenceTrainer,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        planned_counts: tuple[int, ...] | None = None,
    ) -> dict[int, DistillationMetrics]:
        """Run one frozen forward pass and accumulate per-layer router gradients immediately."""
        results: dict[int, DistillationMetrics] = {}

        def on_layer(layer_idx: int, batch: AttentionBatch) -> None:
            results[layer_idx] = trainer.accumulate_layer(
                layer_idx,
                batch,
                planned_counts=planned_counts,
            )

        self.stream_layer_qk(
            model,
            input_ids,
            on_layer,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        return results

    def distill_step(
        self,
        model: nn.Module,
        trainer: MultiLayerReferenceTrainer,
        microbatches: Iterable[dict[str, Tensor | None]],
    ) -> MultiLayerMetrics:
        """Execute one full multi-microbatch joint distillation update over all layers."""
        fp = self.fingerprint(model)
        items = list(microbatches)
        if not items:
            raise ValueError("microbatches must be non-empty")

        lengths_and_heads: list[tuple[int, int]] = []
        for item in items:
            ids = item["input_ids"]
            if ids is None or ids.ndim != 2:
                raise ValueError("each microbatch must provide 2D 'input_ids'")
            mask = item.get("attention_mask")
            lengths = _lengths_from_attention_mask(mask, ids.shape[0], ids.shape[1])
            row_lengths = lengths.tolist() if lengths is not None else [ids.shape[1]] * ids.shape[0]
            for length in row_lengths:
                lengths_and_heads.append((int(length), fp.num_attention_heads))

        planned = eligibility_counts(lengths_and_heads, trainer.bundle.config)
        trainer.begin_step(planned_counts=planned)
        try:
            for item in items:
                self.distill_microbatch(
                    model,
                    trainer,
                    item["input_ids"],
                    attention_mask=item.get("attention_mask"),
                    position_ids=item.get("position_ids"),
                )
        except Exception:
            trainer.abort_step()
            raise
        return trainer.finish_step()

    def evaluate_batch(
        self,
        model: nn.Module,
        trainer: MultiLayerReferenceTrainer,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> MultiLayerMetrics:
        """Compute held-out per-layer distillation KL without modifying parameters."""
        per_layer: dict[int, DistillationMetrics] = {}

        def on_layer(layer_idx: int, batch: AttentionBatch) -> None:
            per_layer[layer_idx] = trainer.evaluate_layer(layer_idx, (batch,))

        self.stream_layer_qk(
            model,
            input_ids,
            on_layer,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        return MultiLayerMetrics(per_layer=per_layer)
