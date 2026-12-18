"""ZHA model adapter for Qwen/Qwen3-4B-Instruct-2507 (and compatible Qwen3 backbones)."""

from collections.abc import Callable, Iterable
import time
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from zha.config import ZHAConfig
from zha.module import ZHA
from zha.train import AttentionBatch, DistillationMetrics, eligibility_counts
from zha.tree import RotateQueries

from .base import (
    BackboneFingerprint,
    MultiLayerMetrics,
    MultiLayerReferenceTrainer,
    RouterBundle,
    ZHACache,
)
from .qwen3_kernels import (
    can_use_triton_add_rms_norm,
    can_use_triton_qk_norm_rope,
    can_use_triton_rms_norm,
    can_use_triton_swiglu,
    triton_add_rms_norm_,
    triton_qk_norm_rope,
    triton_rms_norm,
    triton_swiglu_,
)

QWEN3_4B_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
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

QWEN3_PRESETS: dict[str, ZHAConfig] = {
    "qwen3_4b_wide": ZHAConfig(chunk_size=256, depth=1, num_references=16, p=0.95),
    "qwen3_4b_deep": ZHAConfig(chunk_size=4, depth=6, num_references=16, p=0.95),
}

def get_qwen3_preset(name: str = DEFAULT_QWEN3_PRESET) -> ZHAConfig:
    """Return a named ZHAConfig preset (defaults to qwen3_4b_wide)."""
    if name not in QWEN3_PRESETS:
        raise ValueError(f"unknown Qwen3 preset {name!r}; expected one of: {', '.join(sorted(QWEN3_PRESETS))}")
    return QWEN3_PRESETS[name]

def rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

def apply_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[Tensor, Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

def _module_device(module: nn.Module) -> torch.device | None:
    for tensor in (*module.parameters(), *module.buffers()):
        return tensor.device
    return None

def _build_qwen3_rotate_queries(
    rotary_emb: nn.Module,
    *,
    cached_seq_len: int | None = None,
) -> RotateQueries:
    """Wrap Qwen3's rotary_emb as a differentiable FP32/FP64 RotateQueries callback."""
    table_cache: dict[tuple[torch.device, torch.dtype], tuple[Tensor, Tensor]] = {}

    def get_cos_sin(end_positions: Tensor, target_device: torch.device, target_dtype: torch.dtype, dim: int) -> tuple[Tensor, Tensor]:
        if cached_seq_len is not None:
            key = (target_device, target_dtype)
            cached = table_cache.get(key)
            if cached is None:
                call_device = _module_device(rotary_emb) or target_device
                dummy = torch.empty((1, cached_seq_len, dim), device=call_device, dtype=target_dtype)
                all_ids = torch.arange(cached_seq_len, device=call_device, dtype=torch.long).unsqueeze(0)
                with torch.no_grad(), torch.autocast(device_type=call_device.type, enabled=False):
                    cos_all, sin_all = rotary_emb(dummy, all_ids)
                cached = (
                    cos_all.to(device=target_device, dtype=target_dtype),
                    sin_all.to(device=target_device, dtype=target_dtype),
                )
                table_cache[key] = cached
            idx = end_positions[0].to(device=target_device, dtype=torch.long)
            return cached[0][:, idx][:, None, :, None, :], cached[1][:, idx][:, None, :, None, :]

        batch, count = end_positions.shape
        call_device = _module_device(rotary_emb) or target_device
        dummy = torch.empty((batch, count, dim), device=call_device, dtype=target_dtype)
        with torch.no_grad(), torch.autocast(device_type=call_device.type, enabled=False):
            cos, sin = rotary_emb(dummy, end_positions.to(device=call_device))
        return (
            cos.to(device=target_device, dtype=target_dtype)[:, None, :, None, :],
            sin.to(device=target_device, dtype=target_dtype)[:, None, :, None, :],
        )

    def rotate_queries(node_references: Tensor, end_positions: Tensor) -> Tensor:
        cos, sin = get_cos_sin(end_positions, node_references.device, node_references.dtype, node_references.shape[-1])
        return (node_references * cos) + (rotate_half(node_references) * sin)

    def inverse_rotate(keys: Tensor, end_positions: Tensor) -> Tensor:
        cos, sin = get_cos_sin(end_positions, keys.device, keys.dtype, keys.shape[-1])
        return (keys * cos) - (rotate_half(keys) * sin)

    rotate_queries._inverse_rotate = inverse_rotate  # type: ignore[attr-defined]
    rotate_queries._rotary_emb = rotary_emb  # type: ignore[attr-defined]
    return rotate_queries

def make_qwen3_rotate_queries(rotary_emb: nn.Module) -> RotateQueries:
    """Wrap Qwen3's rotary_emb as a differentiable FP32/FP64 RotateQueries callback."""
    return _build_qwen3_rotate_queries(rotary_emb)

def _extract_rope_theta(config: Any) -> float | None:
    theta = getattr(config, "rope_theta", None)
    if theta is None and isinstance(getattr(config, "rope_parameters", None), dict):
        theta = config.rope_parameters.get("rope_theta")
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
    expected = (torch.arange(seq_len, device=mask.device).unsqueeze(0) < lengths.unsqueeze(1)).to(dtype=torch.int64)
    if not torch.equal(mask, expected):
        raise ValueError("attention_mask must be right-padded with contiguous valid prefixes starting at index 0")
    return lengths

def _validate_lengths(lengths: Tensor, batch: int, seq_len: int) -> Tensor:
    if lengths.shape != (batch,) or lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"lengths must be an integer tensor of shape [{batch}]")
    cpu_lengths = lengths.detach().to(device="cpu", dtype=torch.int64)
    if any(not 0 <= int(count) <= seq_len for count in cpu_lengths.tolist()):
        raise ValueError(f"lengths must be within 0..{seq_len}")
    return cpu_lengths

_SDPA_ENABLE_GQA: bool | None = None

def _sdpa_supports_enable_gqa() -> bool:
    global _SDPA_ENABLE_GQA
    if _SDPA_ENABLE_GQA is None:
        probe = torch.zeros((1, 1, 1, 1), dtype=torch.float32)
        try:
            F.scaled_dot_product_attention(probe, probe, probe, enable_gqa=True)
            _SDPA_ENABLE_GQA = True
        except TypeError:
            _SDPA_ENABLE_GQA = False
    return _SDPA_ENABLE_GQA

def _is_offload_hf_hook(hook: Any) -> bool:
    if hook is None:
        return False
    if getattr(hook, "offload", False) or getattr(hook, "weights_map", None) is not None:
        return True
    nested = getattr(hook, "hooks", None)
    return any(_is_offload_hf_hook(child) for child in nested) if nested is not None else False

def _has_blocking_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or _is_offload_hf_hook(getattr(module, "_hf_hook", None))
    )

def _extract_rms_norm(module: nn.Module, expected_dim: int) -> tuple[Tensor, float] | None:
    weight = getattr(module, "weight", None)
    if not isinstance(weight, Tensor) or weight.ndim != 1 or weight.shape[0] != expected_dim:
        return None
    if getattr(module, "bias", None) is not None:
        return None
    if (
        getattr(module, "offset", 0.0) != 0.0
        or getattr(module, "unit_offset", False)
        or getattr(module, "add_unit_offset", False)
    ):
        return None
    name = type(module).__name__
    if "Gemma" in name:
        return None
    eps = getattr(module, "variance_epsilon", getattr(module, "eps", None))
    if eps is None or isinstance(eps, bool) or not isinstance(eps, (int, float)):
        return None
    if not (hasattr(module, "variance_epsilon") or isinstance(module, nn.RMSNorm) or "RMSNorm" in name):
        return None
    return weight, float(eps)

def _can_fuse_silu_mlp(mlp: nn.Module, config: Any) -> bool:
    if not (hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj") and hasattr(mlp, "down_proj")):
        return False
    if _has_blocking_hooks(mlp.gate_proj) or _has_blocking_hooks(mlp.up_proj) or _has_blocking_hooks(mlp.down_proj):
        return False
    if getattr(config, "hidden_act", "silu") != "silu":
        return False
    act_fn = getattr(mlp, "act_fn", None)
    if act_fn is None:
        return False
    return isinstance(act_fn, nn.SiLU) or type(act_fn).__name__ == "SiLUActivation" or act_fn is F.silu

def _apply_rms_norm(x: Tensor, norm: nn.Module, spec: tuple[Tensor, float] | None) -> Tensor:
    if spec is not None:
        weight, eps = spec
        if can_use_triton_rms_norm(x, weight):
            return triton_rms_norm(x, weight, eps)
    return norm(x)

def _apply_add_rms_norm_(residual: Tensor, delta: Tensor, norm: nn.Module, spec: tuple[Tensor, float] | None) -> Tensor:
    if spec is not None:
        weight, eps = spec
        if can_use_triton_add_rms_norm(residual, delta, weight):
            return triton_add_rms_norm_(residual, delta, weight, eps)
    residual.add_(delta)
    return norm(residual)

def _apply_qk_norm_rope(
    q_raw: Tensor,
    k_raw: Tensor,
    q_norm: nn.Module,
    k_norm: nn.Module,
    q_spec: tuple[Tensor, float] | None,
    k_spec: tuple[Tensor, float] | None,
    cos: Tensor,
    sin: Tensor,
    bsz: int,
    seq_len: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[Tensor, Tensor]:
    q_view = q_raw.view(bsz, seq_len, num_heads, head_dim)
    k_view = k_raw.view(bsz, seq_len, num_kv_heads, head_dim)
    if q_spec is not None and k_spec is not None:
        q_weight, q_eps = q_spec
        k_weight, k_eps = k_spec
        if can_use_triton_qk_norm_rope(q_view, k_view, q_weight, k_weight, cos, sin):
            return triton_qk_norm_rope(q_view, k_view, q_weight, k_weight, cos, sin, q_eps, k_eps)
    q = q_norm(q_view).transpose(1, 2)
    k = k_norm(k_view).transpose(1, 2)
    return apply_rotary_pos_emb(q, k, cos, sin)

def _can_use_inline_qwen3_capture(
    model: nn.Module,
    backbone: nn.Module,
    fp: BackboneFingerprint,
) -> torch.device | None:
    """Return the single non-meta backbone device when inline Q/K capture is safe."""
    config = getattr(model, "config", None) or getattr(backbone, "config", None)
    if getattr(config, "_attn_implementation", None) not in (None, "sdpa"):
        return None
    if getattr(config, "sliding_window", None) is not None and getattr(config, "use_sliding_window", True):
        return None
    if not (hasattr(backbone, "embed_tokens") and hasattr(backbone, "layers") and hasattr(backbone, "rotary_emb")):
        return None
    if len(backbone.layers) != fp.num_layers or fp.head_dim % 2 != 0:
        return None
    if fp.num_attention_heads != fp.num_key_value_heads and not _sdpa_supports_enable_gqa():
        return None
    if (
        _has_blocking_hooks(backbone)
        or _has_blocking_hooks(backbone.embed_tokens)
        or _has_blocking_hooks(backbone.rotary_emb)
    ):
        return None
    expected_groups = fp.num_attention_heads // fp.num_key_value_heads
    for layer in backbone.layers:
        if not all(hasattr(layer, attr) for attr in ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp")):
            return None
        if getattr(layer, "attention_type", "full_attention") != "full_attention":
            return None
        if (
            _has_blocking_hooks(layer)
            or _has_blocking_hooks(layer.input_layernorm)
            or _has_blocking_hooks(layer.post_attention_layernorm)
            or _has_blocking_hooks(layer.mlp)
        ):
            return None
        attn = layer.self_attn
        if isinstance(attn, ZHAQwen3Attention):
            return None
        if not all(hasattr(attn, attr) for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")):
            return None
        if _has_blocking_hooks(attn) or any(
            _has_blocking_hooks(getattr(attn, attr))
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
        ):
            return None
        if getattr(attn, "head_dim", fp.head_dim) != fp.head_dim:
            return None
        if getattr(attn, "num_key_value_groups", expected_groups) != expected_groups:
            return None
        if getattr(attn, "sliding_window", None) is not None or getattr(attn, "is_sliding", False):
            return None
        if getattr(attn, "s_aux", None) is not None:
            return None
        if attn.training and getattr(attn, "attention_dropout", 0.0) != 0.0:
            return None
    devices: set[torch.device] = set()
    for mod in (backbone.embed_tokens, backbone.layers, backbone.rotary_emb):
        for tensor in (*mod.parameters(), *mod.buffers()):
            devices.add(tensor.device)
            if len(devices) > 1 or tensor.device.type == "meta":
                return None
    return next(iter(devices)) if devices else None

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
        self.layer_idx = int(native_attn.layer_idx)
        self.head_dim = int(native_attn.head_dim)
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (
            native_attn.q_proj, native_attn.k_proj, native_attn.v_proj, native_attn.o_proj,
        )
        self.q_norm, self.k_norm = native_attn.q_norm, native_attn.k_norm

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None = None,
        past_key_values: ZHACache | None = None,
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
        if past_key_values is not None and not isinstance(past_key_values, ZHACache):
            raise TypeError("ZHAQwen3Attention requires a ZHACache instance from adapter.create_cache(model)")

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
                self.layer_idx, self.zha, key_states, key_positions, rotate_queries=self.rotate_queries,
            )
        else:
            all_keys, all_values = key_states, value_states
            tree = self.zha.build_tree(key_states, key_positions, rotate_queries=self.rotate_queries)

        if query_len <= self.query_tile_size:
            attn_output = self.zha(query_states, all_keys, all_values, tree, query_indices, p=self.p)
        else:
            attn_output = torch.cat(
                [
                    self.zha(
                        query_states[:, :, s : min(s + self.query_tile_size, query_len)],
                        all_keys,
                        all_values,
                        tree,
                        query_indices[s : min(s + self.query_tile_size, query_len)],
                        p=self.p,
                    )
                    for s in range(0, query_len, self.query_tile_size)
                ],
                dim=2,
            )

        attn_output = attn_output.to(dtype=hidden_states.dtype).transpose(1, 2).reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), None

class Qwen3Adapter:
    """Adapter for Qwen/Qwen3-4B-Instruct-2507 and compatible Qwen3 backbones."""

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
            import transformers
            from transformers import AutoModelForCausalLM
        except ImportError as error:
            raise ImportError("transformers is required to load pretrained Qwen3 weights") from error
        version = tuple(
            int("".join(c for c in p if c.isdigit()) or 0)
            for p in getattr(transformers, "__version__", "0.0").split(".")[:2]
        )
        dtype_key = "dtype" if version >= (4, 56) else "torch_dtype"
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map=device_map,
            attn_implementation=attn_implementation,
            **{dtype_key: dtype, **kwargs},
        )
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        return model

    @staticmethod
    def load_tokenizer(model_id: str = DEFAULT_QWEN3_MODEL_ID, **kwargs: Any) -> Any:
        try:
            from transformers import AutoTokenizer
        except ImportError as error:
            raise ImportError("transformers is required to load Qwen3 tokenizers") from error
        return AutoTokenizer.from_pretrained(model_id, **kwargs)

    def fingerprint(self, model: nn.Module) -> BackboneFingerprint:
        config = getattr(model, "config", None)
        if config is None or getattr(config, "model_type", None) != "qwen3":
            raise ValueError("expected a Qwen3 model with config.model_type == 'qwen3'")
        backbone = _get_qwen3_backbone(model)
        num_layers = int(config.num_hidden_layers)
        if len(backbone.layers) != num_layers:
            raise ValueError(f"num_hidden_layers ({num_layers}) != len(backbone.layers) ({len(backbone.layers)})")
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
        return make_qwen3_rotate_queries(_get_qwen3_backbone(model).rotary_emb)

    def create_bundle(self, model: nn.Module, config: ZHAConfig, *, dtype: torch.dtype = torch.float32) -> RouterBundle:
        fp = self.fingerprint(model)
        backbone = _get_qwen3_backbone(model)
        devices = {
            idx: dev
            for idx in fp.layer_indices
            if (dev := _module_device(backbone.layers[idx].self_attn)) is not None
        }
        return RouterBundle(fp, config, dtype=dtype, devices=devices or None)

    def create_cache(self, model: nn.Module) -> ZHACache:
        return ZHACache(self.fingerprint(model).layer_indices)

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
            current = backbone.layers[idx].self_attn
            native = current.native_attn if isinstance(current, ZHAQwen3Attention) else current
            backbone.layers[idx].self_attn = ZHAQwen3Attention(
                native, bundle.router_for(idx), rotate_queries, query_tile_size=query_tile_size, p=p,
            )
        return model

    def uninstall(self, model: nn.Module) -> nn.Module:
        for layer in _get_qwen3_backbone(model).layers:
            if isinstance(layer.self_attn, ZHAQwen3Attention):
                layer.self_attn = layer.self_attn.native_attn
        return model

    def _ensure_native_attention(self, model: nn.Module) -> nn.Module:
        backbone = _get_qwen3_backbone(model)
        for idx, layer in enumerate(backbone.layers):
            if isinstance(layer.self_attn, ZHAQwen3Attention):
                raise RuntimeError(f"layer {idx} has ZHA installed; uninstall before capturing native Q/K")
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
        bsz, seq_len = input_ids.shape
        lengths = _lengths_from_attention_mask(attention_mask, bsz, seq_len)
        trim = int(lengths.min().item()) if lengths is not None else seq_len
        if trim < 1:
            raise ValueError("all rows must have at least one valid token for query initialization")

        captured: dict[int, Tensor] = {}
        handles: list[Any] = []
        try:
            for idx in fp.layer_indices:
                def hook(_m: nn.Module, _in: Any, out: Tensor, layer_idx: int = idx) -> None:
                    captured[layer_idx] = out.detach().transpose(1, 2)[:, :, :trim].to(device="cpu")

                handles.append(backbone.layers[idx].self_attn.q_norm.register_forward_hook(hook))
            with torch.no_grad():
                # Skip lm_head and drop validated right-padding mask so causal SDPA stays on its fast path.
                backbone(input_ids=input_ids, attention_mask=None, position_ids=position_ids, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        return captured

    def stream_layer_qk(
        self,
        model: nn.Module,
        input_ids: Tensor,
        on_layer_batch: Callable[[int, AttentionBatch], None],
        *,
        attention_mask: Tensor | None = None,
        lengths: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> None:
        """Run frozen native Qwen3 backbone and stream post-RoPE (Q, K) layer-by-layer."""
        fp = self.fingerprint(model)
        backbone = self._ensure_native_attention(model)
        bsz, seq_len = input_ids.shape
        if lengths is not None:
            if attention_mask is not None:
                raise ValueError("pass either attention_mask or lengths, not both")
            cpu_lengths: Tensor | None = _validate_lengths(lengths, bsz, seq_len)
        else:
            mask_lengths = _lengths_from_attention_mask(attention_mask, bsz, seq_len)
            cpu_lengths = mask_lengths.to(device="cpu") if mask_lengths is not None else None
        if cpu_lengths is not None and all(int(count) == seq_len for count in cpu_lengths.tolist()):
            cpu_lengths = None

        inline_device = _can_use_inline_qwen3_capture(model, backbone, fp)
        if inline_device is not None:
            self._stream_layer_qk_inline(
                model, backbone, fp, inline_device, input_ids, on_layer_batch, cpu_lengths, position_ids,
            )
            return

        handles: list[Any] = []
        scratch: dict[int, dict[str, Any]] = {}
        visited: set[int] = set()

        try:
            for idx in fp.layer_indices:
                attn = backbone.layers[idx].self_attn

                def pre_hook(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], i: int = idx) -> None:
                    pos_emb = kwargs.get("position_embeddings") or (args[1] if len(args) >= 2 else None)
                    if pos_emb is None:
                        raise RuntimeError(f"layer {i} self_attn did not receive position_embeddings")
                    scratch[i] = {"pos_emb": pos_emb}

                def q_hook(_m: nn.Module, _in: Any, out: Tensor, i: int = idx) -> None:
                    scratch[i]["q"] = out.detach().transpose(1, 2)

                def k_hook(_m: nn.Module, _in: Any, out: Tensor, i: int = idx) -> None:
                    scratch[i]["k"] = out.detach().transpose(1, 2)

                def post_hook(_m: nn.Module, _args: Any, _out: Any, i: int = idx) -> None:
                    state = scratch.pop(i)
                    cos, sin = state["pos_emb"]
                    q_rot, k_rot = apply_rotary_pos_emb(state["q"], state["k"], cos.detach(), sin.detach())
                    state.clear()
                    pos = position_ids.to(device=q_rot.device) if position_ids is not None else None
                    on_layer_batch(i, AttentionBatch(q_rot.detach(), k_rot.detach(), lengths=cpu_lengths, positions=pos))
                    visited.add(i)

                handles.append(attn.register_forward_pre_hook(pre_hook, with_kwargs=True))
                handles.append(attn.q_norm.register_forward_hook(q_hook))
                handles.append(attn.k_norm.register_forward_hook(k_hook))
                handles.append(attn.register_forward_hook(post_hook))

            with torch.no_grad():
                # Skip lm_head and drop validated right-padding mask so causal SDPA stays on its fast path.
                backbone(input_ids=input_ids, attention_mask=None, position_ids=position_ids, use_cache=False)
        finally:
            scratch.clear()
            for handle in handles:
                handle.remove()

        if len(visited) != fp.num_layers:
            raise RuntimeError("did not stream Q/K for every Qwen3 layer")

    @staticmethod
    def _stream_layer_qk_inline(
        model: nn.Module,
        backbone: nn.Module,
        fp: BackboneFingerprint,
        device: torch.device,
        input_ids: Tensor,
        on_layer_batch: Callable[[int, AttentionBatch], None],
        cpu_lengths: Tensor | None,
        position_ids: Tensor | None,
    ) -> None:
        """Run frozen Qwen3 layers inline to avoid duplicate RoPE and fuse norm/SwiGLU ops."""
        config = getattr(model, "config", None) or getattr(backbone, "config", None)
        bsz, seq_len = input_ids.shape
        num_heads = fp.num_attention_heads
        num_kv_heads = fp.num_key_value_heads
        head_dim = fp.head_dim
        enable_gqa = num_heads != num_kv_heads
        last_idx = fp.num_layers - 1

        with torch.no_grad():
            ids = input_ids if input_ids.device == device else input_ids.to(device=device)
            hidden_states = backbone.embed_tokens(ids)
            if not hidden_states.is_contiguous():
                hidden_states = hidden_states.contiguous()
            hidden_dim = int(hidden_states.shape[-1])
            if position_ids is None:
                rope_pos_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0)
                pos_out: Tensor | None = None
            else:
                pos_out = position_ids if position_ids.device == device else position_ids.to(device=device)
                rope_pos_ids = pos_out.to(dtype=torch.long)
                if rope_pos_ids.ndim == 1:
                    rope_pos_ids = rope_pos_ids.unsqueeze(0)
            cos, sin = backbone.rotary_emb(hidden_states, rope_pos_ids)
            cos = cos.detach()
            sin = sin.detach()

            first_ln = backbone.layers[0].input_layernorm
            normed = _apply_rms_norm(hidden_states, first_ln, _extract_rms_norm(first_ln, hidden_dim))
            for idx, layer in enumerate(backbone.layers):
                attn = layer.self_attn
                q_raw = attn.q_proj(normed)
                k_raw = attn.k_proj(normed)
                q_rot, k_rot = _apply_qk_norm_rope(
                    q_raw, k_raw,
                    attn.q_norm, attn.k_norm,
                    _extract_rms_norm(attn.q_norm, head_dim),
                    _extract_rms_norm(attn.k_norm, head_dim),
                    cos, sin,
                    bsz, seq_len, num_heads, num_kv_heads, head_dim,
                )
                del q_raw, k_raw
                if idx == last_idx:
                    del normed
                    on_layer_batch(idx, AttentionBatch(q_rot.detach(), k_rot.detach(), lengths=cpu_lengths, positions=pos_out))
                    del q_rot, k_rot
                    break

                v_states = attn.v_proj(normed).view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
                del normed
                if seq_len == 0:
                    attn_out = q_rot.new_empty(q_rot.shape)
                else:
                    scaling = float(getattr(attn, "scaling", head_dim ** -0.5))
                    if enable_gqa:
                        attn_out = F.scaled_dot_product_attention(
                            q_rot, k_rot, v_states, attn_mask=None, dropout_p=0.0,
                            is_causal=True, scale=scaling, enable_gqa=True,
                        )
                    else:
                        attn_out = F.scaled_dot_product_attention(
                            q_rot, k_rot, v_states, attn_mask=None, dropout_p=0.0,
                            is_causal=True, scale=scaling,
                        )
                del v_states
                attn_proj = attn.o_proj(attn_out.transpose(1, 2).reshape(bsz, seq_len, num_heads * head_dim))
                del attn_out
                post_ln = layer.post_attention_layernorm
                normed = _apply_add_rms_norm_(hidden_states, attn_proj, post_ln, _extract_rms_norm(post_ln, hidden_dim))
                del attn_proj

                on_layer_batch(idx, AttentionBatch(q_rot.detach(), k_rot.detach(), lengths=cpu_lengths, positions=pos_out))
                del q_rot, k_rot

                mlp = layer.mlp
                if _can_fuse_silu_mlp(mlp, config):
                    gate = mlp.gate_proj(normed)
                    up = mlp.up_proj(normed)
                    del normed
                    gate = triton_swiglu_(gate, up) if can_use_triton_swiglu(gate, up) else F.silu(gate).mul_(up)
                    del up
                    mlp_out = mlp.down_proj(gate)
                    del gate
                else:
                    mlp_out = mlp(normed)
                    del normed
                next_ln = backbone.layers[idx + 1].input_layernorm
                normed = _apply_add_rms_norm_(hidden_states, mlp_out, next_ln, _extract_rms_norm(next_ln, hidden_dim))
                del mlp_out

    def distill_microbatch(
        self,
        model: nn.Module,
        trainer: MultiLayerReferenceTrainer,
        input_ids: Tensor,
        *,
        attention_mask: Tensor | None = None,
        lengths: Tensor | None = None,
        position_ids: Tensor | None = None,
        planned_counts: tuple[int, ...] | None = None,
        timing: dict[str, Any] | None = None,
    ) -> dict[int, DistillationMetrics]:
        results: dict[int, DistillationMetrics] = {}
        backbone = _get_qwen3_backbone(model)
        cached_rotate: RotateQueries | None = None
        if position_ids is None and getattr(trainer.rotate_queries, "_rotary_emb", None) is backbone.rotary_emb:
            cached_rotate = _build_qwen3_rotate_queries(backbone.rotary_emb, cached_seq_len=int(input_ids.shape[1]))

        def on_layer(layer_idx: int, batch: AttentionBatch) -> None:
            if timing is None:
                results[layer_idx] = trainer.accumulate_layer(
                    layer_idx, batch, planned_counts=planned_counts, rotate_queries=cached_rotate,
                )
                return
            if batch.queries.device.type == "cuda":
                stream = torch.cuda.current_stream(batch.queries.device)
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record(stream)
                results[layer_idx] = trainer.accumulate_layer(
                    layer_idx, batch, planned_counts=planned_counts, rotate_queries=cached_rotate,
                )
                end_evt.record(stream)
                timing.setdefault("cuda_events", []).append((start_evt, end_evt))
            else:
                t0 = time.perf_counter()
                results[layer_idx] = trainer.accumulate_layer(
                    layer_idx, batch, planned_counts=planned_counts, rotate_queries=cached_rotate,
                )
                timing["zha_seconds"] = timing.get("zha_seconds", 0.0) + (time.perf_counter() - t0)

        self.stream_layer_qk(
            model,
            input_ids,
            on_layer,
            attention_mask=attention_mask,
            lengths=lengths,
            position_ids=position_ids,
        )
        return results

    def distill_step(
        self,
        model: nn.Module,
        trainer: MultiLayerReferenceTrainer,
        microbatches: Iterable[dict[str, Tensor | None]],
        *,
        timing: dict[str, Any] | None = None,
    ) -> MultiLayerMetrics:
        """Execute one full multi-microbatch joint distillation update over all layers."""
        fp = self.fingerprint(model)
        items = list(microbatches)
        if not items:
            raise ValueError("microbatches must be non-empty")

        lengths_and_heads: list[tuple[int, int]] = []
        prepared: list[tuple[dict[str, Tensor | None], Tensor | None]] = []
        for item in items:
            ids = item["input_ids"]
            if ids is None or ids.ndim != 2:
                raise ValueError("each microbatch must provide 2D 'input_ids'")
            item_lengths = item.get("lengths")
            if item_lengths is not None:
                cpu_len: Tensor | None = _validate_lengths(item_lengths, ids.shape[0], ids.shape[1])
            elif item.get("attention_mask") is not None:
                mask_len = _lengths_from_attention_mask(item.get("attention_mask"), ids.shape[0], ids.shape[1])
                cpu_len = mask_len.to(device="cpu") if mask_len is not None else None
            else:
                cpu_len = None
            row_lengths = cpu_len.tolist() if cpu_len is not None else [ids.shape[1]] * ids.shape[0]
            lengths_and_heads.extend((int(length), fp.num_attention_heads) for length in row_lengths)
            prepared.append((item, cpu_len))

        trainer.begin_step(planned_counts=eligibility_counts(lengths_and_heads, trainer.bundle.config))
        try:
            for item, cpu_len in prepared:
                self.distill_microbatch(
                    model,
                    trainer,
                    item["input_ids"],  # type: ignore[arg-type]
                    lengths=cpu_len,
                    position_ids=item.get("position_ids"),
                    timing=timing,
                )
        except Exception:
            trainer.abort_step()
            raise
        return trainer.finish_step()
