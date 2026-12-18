"""Unit, parity, cache-lifecycle, and distillation tests for adapters/base.py and adapters/qwen3.py."""

from dataclasses import dataclass
from math import sqrt
from typing import Any

import pytest
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from adapters import (
    DEFAULT_QWEN3_MODEL_ID,
    DEFAULT_QWEN3_PRESET,
    QWEN3_4B_FINGERPRINT,
    QWEN3_4B_GENERATION_DEFAULTS,
    QWEN3_4B_MAX_POSITION_EMBEDDINGS,
    QWEN3_4B_MODEL_ID,
    BackboneFingerprint,
    MultiLayerReferenceTrainer,
    Qwen3Adapter,
    RouterBundle,
    ZHACache,
    ZHAQwen3Attention,
    apply_rotary_pos_emb,
    get_qwen3_preset,
)
from zha.config import TrainingConfig, ZHAConfig
from zha.train import AttentionBatch, distillation_loss

@dataclass
class _TinyQwen3Config:
    model_type: str = "qwen3"
    vocab_size: int = 64
    # Mirror Qwen3-4B-Instruct-2507 where num_attention_heads * head_dim != hidden_size (32 != 24).
    hidden_size: int = 24
    intermediate_size: int = 48
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 8
    rope_theta: float = 5_000_000.0
    rms_norm_eps: float = 1e-6
    _name_or_path: str = QWEN3_4B_MODEL_ID

class _TinyQwen3RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

class _TinyQwen3RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, rope_theta: float) -> None:
        super().__init__()
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: Tensor, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        freqs = torch.einsum("bi,j->bij", position_ids.to(dtype=torch.float64), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype, device=x.device), emb.sin().to(dtype=x.dtype, device=x.device)

class _TinyQwen3Attention(nn.Module):
    def __init__(self, config: _TinyQwen3Config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = _TinyQwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = _TinyQwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None = None,
        past_key_values: ZHACache | None = None,
        cache_position: Tensor | None = None,
        **kwargs,
    ) -> tuple[Tensor, Tensor | None]:
        del attention_mask, cache_position, kwargs
        input_shape = hidden_states.shape[:-1]
        bsz, q_len = input_shape
        hidden_shape = (*input_shape, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        past_len = past_key_values.get_seq_length(self.layer_idx) if past_key_values is not None else 0
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)
        kv_len = k.shape[2]
        k_rep = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v_rep = v.repeat_interleave(self.num_key_value_groups, dim=1)
        scores = torch.matmul(q, k_rep.transpose(-1, -2)) / sqrt(self.head_dim)
        q_idx = torch.arange(past_len, past_len + q_len, device=q.device)[:, None]
        k_idx = torch.arange(kv_len, device=q.device)[None, :]
        scores = scores.masked_fill(k_idx > q_idx, -torch.inf)
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v_rep)
        out = out.transpose(1, 2).reshape(bsz, q_len, -1)
        return self.o_proj(out), None

class _TinyQwen3MLP(nn.Module):
    def __init__(self, config: _TinyQwen3Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class _TinyQwen3DecoderLayer(nn.Module):
    def __init__(self, config: _TinyQwen3Config, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = _TinyQwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _TinyQwen3Attention(config, layer_idx)
        self.post_attention_layernorm = _TinyQwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = _TinyQwen3MLP(config)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        attention_mask: Tensor | None = None,
        past_key_values: ZHACache | None = None,
        cache_position: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        attn_out, _ = self.self_attn(
            normed,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + attn_out
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states

class _TinyQwen3Model(nn.Module):
    def __init__(self, config: _TinyQwen3Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([_TinyQwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = _TinyQwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = _TinyQwen3RotaryEmbedding(config.head_dim, config.rope_theta)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: ZHACache | None = None,
        use_cache: bool = False,
    ) -> Tensor:
        del use_cache
        bsz, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)
        past_len = past_key_values.get_seq_length(0) if past_key_values is not None else 0
        cache_position = torch.arange(past_len, past_len + seq_len, device=input_ids.device, dtype=torch.long)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0).expand(bsz, -1)
        pos_emb = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                position_embeddings=pos_emb,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_ids=position_ids,
            )
        return self.norm(hidden_states)

class _TinyQwen3ForCausalLM(nn.Module):
    def __init__(self, config: _TinyQwen3Config) -> None:
        super().__init__()
        self.config = config
        self.model = _TinyQwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: ZHACache | None = None,
        use_cache: bool = False,
    ) -> Tensor:
        hidden = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        return self.lm_head(hidden)

def _build_tiny_qwen3(*, seed: int = 0, dtype: torch.dtype = torch.float64, **overrides) -> _TinyQwen3ForCausalLM:
    torch.manual_seed(seed)
    config = _TinyQwen3Config(**overrides)
    model = _TinyQwen3ForCausalLM(config).to(dtype=dtype)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model

def test_qwen3_4b_presets_and_fingerprint_isolation(tmp_path) -> None:
    assert DEFAULT_QWEN3_MODEL_ID == "Qwen/Qwen3-4B-Instruct-2507"
    assert DEFAULT_QWEN3_PRESET == "qwen3_4b_wide"
    assert QWEN3_4B_MAX_POSITION_EMBEDDINGS == 262_144
    assert QWEN3_4B_GENERATION_DEFAULTS == {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}
    assert QWEN3_4B_FINGERPRINT.hidden_size == 2560
    assert QWEN3_4B_FINGERPRINT.rope_theta == 5_000_000.0

    wide = get_qwen3_preset()
    deep = get_qwen3_preset("qwen3_4b_deep")
    assert (wide.chunk_size, wide.depth, wide.num_references, wide.p) == (256, 1, 16, 0.95)
    assert (deep.chunk_size, deep.depth, deep.num_references, deep.p) == (4, 6, 16, 0.95)
    with pytest.raises(ValueError, match="unknown Qwen3 preset"):
        get_qwen3_preset("qwen3_unknown")

    other_hidden_fp = BackboneFingerprint(
        model_type="qwen3",
        num_layers=36,
        layer_indices=tuple(range(36)),
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        hidden_size=4096,
        rope_theta=1_000_000.0,
    )
    assert not QWEN3_4B_FINGERPRINT.matches(other_hidden_fp)
    old_4b_rope = BackboneFingerprint(
        model_type="qwen3",
        num_layers=36,
        layer_indices=tuple(range(36)),
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        hidden_size=2560,
        rope_theta=1_000_000.0,
    )
    assert not QWEN3_4B_FINGERPRINT.matches(old_4b_rope)

    bundle_4b = RouterBundle(QWEN3_4B_FINGERPRINT, wide)
    assert bundle_4b.trainable_parameter_count() == 36 * 8 * 16 * 128 == 589_824

    ckpt = tmp_path / "qwen3_4b_router.pt"
    bundle_4b.save(ckpt, metadata={"preset": "qwen3_4b_wide"})
    loaded = RouterBundle.load(ckpt, expected_fingerprint=QWEN3_4B_FINGERPRINT)
    assert torch.equal(
        loaded.router_for(0).reference_queries,
        bundle_4b.router_for(0).reference_queries,
    )
    with pytest.raises(ValueError, match="different backbone"):
        RouterBundle.load(ckpt, expected_fingerprint=other_hidden_fp)
    with pytest.raises(ValueError, match="different backbone"):
        RouterBundle.load(ckpt, expected_fingerprint=old_4b_rope)

    other_bundle = RouterBundle(other_hidden_fp, wide)
    with pytest.raises(ValueError, match="does not match target backbone"):
        other_bundle.load_into(ckpt)

def test_qwen3_no_pruning_parity_and_uninstall() -> None:
    model = _build_tiny_qwen3(seed=1, dtype=torch.float64)
    adapter = Qwen3Adapter()
    cfg = ZHAConfig(chunk_size=2, depth=2, num_references=4, p=1.0)
    bundle = adapter.create_bundle(model, cfg, dtype=torch.float64)
    tokens = torch.randint(0, model.config.vocab_size, (2, 13))

    with torch.no_grad():
        native_logits = model(tokens)

    adapter.install(model, bundle, query_tile_size=5, p=1.0)
    assert all(isinstance(layer.self_attn, ZHAQwen3Attention) for layer in model.model.layers)
    with torch.no_grad():
        zha_one_shot = model(tokens)
        cache = adapter.create_cache(model)
        zha_cached = model(tokens, past_key_values=cache, use_cache=True)

    torch.testing.assert_close(zha_one_shot, native_logits, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(zha_cached, native_logits, atol=1e-10, rtol=1e-8)

    adapter.uninstall(model)
    assert all(isinstance(layer.self_attn, _TinyQwen3Attention) for layer in model.model.layers)
    with torch.no_grad():
        restored_logits = model(tokens)
    torch.testing.assert_close(restored_logits, native_logits, atol=0.0, rtol=0.0)

def test_broken_rope_callback_is_detected() -> None:
    model = _build_tiny_qwen3(seed=2, dtype=torch.float64)
    adapter = Qwen3Adapter()
    cfg = ZHAConfig(chunk_size=2, depth=2, num_references=4, p=0.7)
    bundle = adapter.create_bundle(model, cfg, dtype=torch.float64)
    tokens = torch.randint(0, model.config.vocab_size, (1, 15))

    captured: dict[int, AttentionBatch] = {}
    adapter.stream_layer_qk(model, tokens, lambda idx, batch: captured.__setitem__(idx, batch))

    exact_rotate = adapter.make_rotate_queries(model)
    broken_rotate = lambda refs, end_pos: -refs

    exact_loss = distillation_loss(bundle.router_for(0), captured[0], rotate_queries=exact_rotate).loss
    broken_loss = distillation_loss(bundle.router_for(0), captured[0], rotate_queries=broken_rotate).loss
    assert abs(float(exact_loss.item()) - float(broken_loss.item())) > 1e-3

def test_chunked_prefill_cached_decode_and_cache_lifecycle() -> None:
    model = _build_tiny_qwen3(seed=3, dtype=torch.float64)
    adapter = Qwen3Adapter()
    cfg = ZHAConfig(chunk_size=2, depth=2, num_references=4, p=0.85)
    bundle = adapter.create_bundle(model, cfg, dtype=torch.float64)
    adapter.install(model, bundle, query_tile_size=4)

    tokens = torch.randint(0, model.config.vocab_size, (2, 17))
    with torch.no_grad():
        full_cache = adapter.create_cache(model)
        full_logits = model(tokens, past_key_values=full_cache, use_cache=True)

        # Chunked prefill (5 + 4 + 3) followed by single-token decode (5 steps).
        step_cache = adapter.create_cache(model)
        parts: list[Tensor] = []
        for start, end in ((0, 5), (5, 9), (9, 12)):
            parts.append(model(tokens[:, start:end], past_key_values=step_cache, use_cache=True))
        for pos in range(12, 17):
            parts.append(model(tokens[:, pos : pos + 1], past_key_values=step_cache, use_cache=True))
        incremental_logits = torch.cat(parts, dim=1)

    torch.testing.assert_close(incremental_logits, full_logits, atol=1e-10, rtol=1e-8)

    # Interleaved independent requests share no mutable module state.
    req_a = tokens[:1]
    req_b = torch.randint(0, model.config.vocab_size, (1, 17))
    cache_a = adapter.create_cache(model)
    cache_b = adapter.create_cache(model)
    with torch.no_grad():
        ref_a = model(req_a)
        ref_b = model(req_b)
        out_a1 = model(req_a[:, :9], past_key_values=cache_a, use_cache=True)
        out_b1 = model(req_b[:, :6], past_key_values=cache_b, use_cache=True)
        out_a2 = model(req_a[:, 9:], past_key_values=cache_a, use_cache=True)
        out_b2 = model(req_b[:, 6:], past_key_values=cache_b, use_cache=True)
    torch.testing.assert_close(torch.cat((out_a1, out_a2), dim=1), ref_a, atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(torch.cat((out_b1, out_b2), dim=1), ref_b, atol=1e-10, rtol=1e-8)

    # Batch reorder and repeat consistency.
    reorder_cache = adapter.create_cache(model)
    with torch.no_grad():
        model(tokens[:, :10], past_key_values=reorder_cache, use_cache=True)
        reorder_cache.batch_select_indices(torch.tensor([1, 0]))
        swapped_next = model(tokens[[1, 0], 10:11], past_key_values=reorder_cache, use_cache=True)
    torch.testing.assert_close(swapped_next, full_logits[[1, 0], 10:11], atol=1e-10, rtol=1e-8)

    repeat_cache = adapter.create_cache(model)
    with torch.no_grad():
        model(tokens[:1, :10], past_key_values=repeat_cache, use_cache=True)
        repeat_cache.batch_repeat_interleave(2)
        rep_next = model(tokens[:1, 10:11].repeat(2, 1), past_key_values=repeat_cache, use_cache=True)
    torch.testing.assert_close(rep_next[0], full_logits[0, 10:11], atol=1e-10, rtol=1e-8)
    torch.testing.assert_close(rep_next[1], full_logits[0, 10:11], atol=1e-10, rtol=1e-8)

    # Cache reset works cleanly.
    repeat_cache.reset()
    assert repeat_cache.get_seq_length(0) == 0

    # Unsupported cache operations and bad arguments fail explicitly.
    with pytest.raises(NotImplementedError, match="eviction"):
        full_cache.crop(4)
    with pytest.raises(NotImplementedError, match="beam search"):
        full_cache.reorder_cache(torch.tensor([0, 1]))

    class _PlainCache:
        def get_seq_length(self, layer_idx: int = 0) -> int:
            del layer_idx
            return 0

    with pytest.raises(TypeError, match="ZHACache"):
        model(tokens[:, :4], past_key_values=_PlainCache(), use_cache=True)
    with pytest.raises(NotImplementedError, match="dense attention weights"):
        layer0 = model.model.layers[0].self_attn
        hidden = torch.randn(1, 4, model.config.hidden_size, dtype=torch.float64)
        pos_emb = model.model.rotary_emb(hidden, torch.arange(4).unsqueeze(0))
        layer0(hidden, pos_emb, output_attentions=True)

    # Legacy HF kwarg `past_key_value` (singular) works identically.
    legacy_cache = adapter.create_cache(model)
    with torch.no_grad():
        layer0 = model.model.layers[0].self_attn
        hidden = torch.randn(1, 5, model.config.hidden_size, dtype=torch.float64)
        pos_emb = model.model.rotary_emb(hidden, torch.arange(5).unsqueeze(0))
        out_legacy, _ = layer0(hidden, pos_emb, past_key_value=legacy_cache)
        modern_cache = adapter.create_cache(model)
        out_modern, _ = layer0(hidden, pos_emb, past_key_values=modern_cache)
    torch.testing.assert_close(out_legacy, out_modern, atol=0.0, rtol=0.0)

def test_seeded_pre_rope_initialization_and_multilayer_distillation(tmp_path) -> None:
    model = _build_tiny_qwen3(seed=4, dtype=torch.float64)
    adapter = Qwen3Adapter()
    cfg = ZHAConfig(chunk_size=2, depth=2, num_references=4, p=0.95)
    bundle = adapter.create_bundle(model, cfg, dtype=torch.float64)
    bundle_same = adapter.create_bundle(model, cfg, dtype=torch.float64)

    tokens = torch.randint(0, model.config.vocab_size, (2, 11))
    pre_rope = adapter.collect_pre_rope_queries(model, tokens)
    bundle.initialize_from_queries(pre_rope, seed=123)
    bundle_same.initialize_from_queries(pre_rope, seed=123)
    for idx in bundle.layer_indices:
        ref = bundle.router_for(idx).reference_queries
        torch.testing.assert_close(ref, bundle_same.router_for(idx).reference_queries, atol=0.0, rtol=0.0)
        torch.testing.assert_close(ref.norm(dim=-1), torch.ones_like(ref[..., 0]), atol=1e-10, rtol=1e-8)

    # Verify layer-averaged gradient matches direct autograd on (loss_0 + loss_1) / 2.
    rotate = adapter.make_rotate_queries(model)
    captured: dict[int, AttentionBatch] = {}
    adapter.stream_layer_qk(model, tokens, lambda idx, batch: captured.__setitem__(idx, batch))

    direct_grads: dict[int, Tensor] = {}
    for idx in bundle.layer_indices:
        bundle.router_for(idx).reference_queries.grad = None
    total_direct = sum(
        distillation_loss(bundle.router_for(idx), captured[idx], rotate_queries=rotate).loss
        for idx in bundle.layer_indices
    ) / len(bundle.layer_indices)
    total_direct.backward()
    for idx in bundle.layer_indices:
        direct_grads[idx] = bundle.router_for(idx).reference_queries.grad.clone()

    train_cfg = TrainingConfig(steps=10, warmup_steps=2, learning_rate=0.05, grad_clip=100.0)
    trainer_single = MultiLayerReferenceTrainer(bundle, train_cfg, rotate_queries=rotate)
    trainer_split = MultiLayerReferenceTrainer(bundle_same, train_cfg, rotate_queries=rotate)

    # Check single-microbatch vs 2-microbatch accumulation agreement + frozen backbone checksums.
    before_checksums = {name: param.detach().clone() for name, param in model.named_parameters()}
    trainer_single.begin_step()
    adapter.distill_microbatch(model, trainer_single, tokens)
    num_layers = len(bundle.layer_indices)
    for idx in bundle.layer_indices:
        torch.testing.assert_close(
            bundle.router_for(idx).reference_queries.grad / num_layers,
            direct_grads[idx],
            atol=1e-10,
            rtol=1e-8,
        )
    metrics_single = trainer_single.finish_step()

    metrics_split = adapter.distill_step(
        model,
        trainer_split,
        [{"input_ids": tokens[:1]}, {"input_ids": tokens[1:]}],
    )
    torch.testing.assert_close(metrics_split.mean_loss, metrics_single.mean_loss, atol=1e-10, rtol=1e-8)
    for idx in bundle.layer_indices:
        torch.testing.assert_close(
            bundle_same.router_for(idx).reference_queries,
            bundle.router_for(idx).reference_queries,
            atol=1e-10,
            rtol=1e-8,
        )
    for name, param in model.named_parameters():
        assert torch.equal(param, before_checksums[name])

    # Confirm direct_grads were nonzero and matched expected magnitude (step changed refs).
    for idx in bundle.layer_indices:
        assert direct_grads[idx].norm().item() > 0

    # Verify loss decreases over several steps and checkpoint resume is exact.
    initial_eval = sum(trainer_single.evaluate_layer(i, (captured[i],)).loss.item() for i in bundle.layer_indices)
    for _ in range(4):
        adapter.distill_step(model, trainer_single, [{"input_ids": tokens}])
    later_eval = sum(trainer_single.evaluate_layer(i, (captured[i],)).loss.item() for i in bundle.layer_indices)
    assert later_eval < initial_eval

    ckpt_path = tmp_path / "nested" / "qwen3_trainer.pt"
    trainer_single.save_checkpoint(ckpt_path, data_state={"cursor": 5})

    resumed_bundle = adapter.create_bundle(model, cfg, dtype=torch.float64)
    resumed_trainer = MultiLayerReferenceTrainer(resumed_bundle, train_cfg, rotate_queries=rotate)
    data_state = resumed_trainer.load_checkpoint(ckpt_path)
    assert data_state == {"cursor": 5}
    assert resumed_trainer.completed_steps == trainer_single.completed_steps

    m_orig = adapter.distill_step(model, trainer_single, [{"input_ids": tokens}])
    m_resumed = adapter.distill_step(model, resumed_trainer, [{"input_ids": tokens}])
    torch.testing.assert_close(m_resumed.mean_loss, m_orig.mean_loss, atol=1e-12, rtol=1e-10)
    for idx in bundle.layer_indices:
        torch.testing.assert_close(
            resumed_bundle.router_for(idx).reference_queries,
            bundle.router_for(idx).reference_queries,
            atol=1e-12,
            rtol=1e-10,
        )

def test_attention_mask_validation_and_hook_cleanup() -> None:
    model = _build_tiny_qwen3(seed=5, dtype=torch.float64)
    adapter = Qwen3Adapter()
    cfg = ZHAConfig(chunk_size=2, depth=2, num_references=4, p=0.95)
    bundle = adapter.create_bundle(model, cfg, dtype=torch.float64)
    trainer = MultiLayerReferenceTrainer(
        bundle,
        TrainingConfig(steps=4, warmup_steps=1),
        rotate_queries=adapter.make_rotate_queries(model),
    )

    tokens = torch.randint(0, model.config.vocab_size, (2, 10))
    right_padded = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]])
    metrics = adapter.distill_step(model, trainer, [{"input_ids": tokens, "attention_mask": right_padded}])
    assert torch.isfinite(metrics.mean_loss)

    left_padded = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]])
    with pytest.raises(ValueError, match="right-padded"):
        adapter.distill_step(model, trainer, [{"input_ids": tokens, "attention_mask": left_padded}])

    # Ensure hooks are always cleaned up even when a callback raises.
    def boom(_layer_idx: int, _batch: AttentionBatch) -> None:
        raise RuntimeError("injected failure")

    with pytest.raises(RuntimeError, match="injected failure"):
        adapter.stream_layer_qk(model, tokens, boom)
    for layer in model.model.layers:
        attn = layer.self_attn
        assert not attn._forward_pre_hooks
        assert not attn._forward_hooks
        assert not attn.q_norm._forward_hooks
        assert not attn.k_norm._forward_hooks

def test_capture_skips_lm_head_and_mask_caches_rope_and_matches_inverse_rope() -> None:
    model = _build_tiny_qwen3(seed=6, dtype=torch.float64)
    adapter = Qwen3Adapter()
    # C=2 < R=4 exercises the inverse-RoPE fast path at level 1.
    cfg = ZHAConfig(chunk_size=2, depth=2, num_references=4, p=0.95)
    tokens = torch.randint(0, model.config.vocab_size, (2, 12))
    mask = torch.tensor([[1] * 12, [1] * 9 + [0] * 3], dtype=torch.long)
    lengths = torch.tensor([12, 9], dtype=torch.long)
    tokens_alt_pad = tokens.clone()
    tokens_alt_pad[1, 9:] = (tokens_alt_pad[1, 9:] + 7) % model.config.vocab_size

    seen_masks: list[Tensor | None] = []
    orig_backbone_fwd = model.model.forward

    def spy_backbone(*args: Any, **kwargs: Any) -> Tensor:
        seen_masks.append(kwargs.get("attention_mask"))
        return orig_backbone_fwd(*args, **kwargs)

    rope_calls = 0
    orig_rope_fwd = model.model.rotary_emb.forward

    def spy_rope(*args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        nonlocal rope_calls
        rope_calls += 1
        return orig_rope_fwd(*args, **kwargs)

    def forbid_lm_head(*args: Any, **kwargs: Any) -> Tensor:
        raise AssertionError("lm_head must not be called during Q/K capture or distillation")

    model.model.forward = spy_backbone  # type: ignore[method-assign]
    model.model.rotary_emb.forward = spy_rope  # type: ignore[method-assign]
    model.lm_head.forward = forbid_lm_head  # type: ignore[method-assign]

    adapter.collect_pre_rope_queries(model, tokens, attention_mask=mask)
    assert seen_masks == [None]

    base_bundle = adapter.create_bundle(model, cfg, dtype=torch.float64)
    plain_bundle = adapter.create_bundle(model, cfg, dtype=torch.float64)
    alt_bundle = adapter.create_bundle(model, cfg, dtype=torch.float64)
    with torch.no_grad():
        for idx in base_bundle.layer_indices:
            w = base_bundle.router_for(idx).reference_queries
            plain_bundle.router_for(idx).reference_queries.copy_(w)
            alt_bundle.router_for(idx).reference_queries.copy_(w)

    qwen_rotate = adapter.make_rotate_queries(model)
    plain_rotate = lambda q, pos: qwen_rotate(q, pos)  # strips _inverse_rotate and _rotary_emb
    tcfg = TrainingConfig(steps=4, warmup_steps=1, query_tile_size=4, key_tile_size=4, node_tile_size=2)
    trainer_fast = MultiLayerReferenceTrainer(base_bundle, tcfg, rotate_queries=qwen_rotate)
    trainer_plain = MultiLayerReferenceTrainer(plain_bundle, tcfg, rotate_queries=plain_rotate)
    trainer_alt = MultiLayerReferenceTrainer(alt_bundle, tcfg, rotate_queries=qwen_rotate)

    rope_calls = 0
    seen_masks.clear()
    m_fast = adapter.distill_step(model, trainer_fast, [{"input_ids": tokens, "attention_mask": mask}])
    # 1 call from inline backbone RoPE + 1 cached table call shared across all layers, levels, and tree rebuild.
    assert rope_calls == 2
    # Inline Q/K capture bypasses backbone.forward to avoid duplicate RoPE and trailing-layer work.
    assert seen_masks == []

    m_plain = adapter.distill_step(model, trainer_plain, [{"input_ids": tokens, "lengths": lengths}])
    m_alt = adapter.distill_step(model, trainer_alt, [{"input_ids": tokens_alt_pad, "lengths": lengths}])
    torch.testing.assert_close(m_fast.mean_loss, m_plain.mean_loss, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(m_alt.mean_loss, m_plain.mean_loss, atol=1e-12, rtol=1e-10)
    for idx in base_bundle.layer_indices:
        torch.testing.assert_close(
            base_bundle.router_for(idx).reference_queries,
            plain_bundle.router_for(idx).reference_queries,
            atol=1e-10,
            rtol=1e-8,
        )
        torch.testing.assert_close(
            alt_bundle.router_for(idx).reference_queries,
            plain_bundle.router_for(idx).reference_queries,
            atol=1e-10,
            rtol=1e-8,
        )

    # Hook-based fallback (e.g. when eager attention is requested) still calls backbone.forward with attention_mask=None.
    model.config._attn_implementation = "eager"
    seen_masks.clear()
    fallback_captured: dict[int, AttentionBatch] = {}
    adapter.stream_layer_qk(
        model, tokens, lambda i, b: fallback_captured.__setitem__(i, b), attention_mask=mask,
    )
    assert seen_masks == [None]
    del model.config._attn_implementation

    inline_captured: dict[int, AttentionBatch] = {}
    adapter.stream_layer_qk(
        model, tokens, lambda i, b: inline_captured.__setitem__(i, b), attention_mask=mask,
    )
    for idx in base_bundle.layer_indices:
        torch.testing.assert_close(inline_captured[idx].queries, fallback_captured[idx].queries, atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(inline_captured[idx].keys, fallback_captured[idx].keys, atol=1e-12, rtol=1e-10)

    with pytest.raises(ValueError, match="not both"):
        adapter.stream_layer_qk(model, tokens, lambda _i, _b: None, attention_mask=mask, lengths=lengths)

def test_inline_capture_drops_duplicate_rope_skips_last_tail_and_respects_fallbacks(monkeypatch) -> None:
    import adapters.qwen3 as qwen3_mod
    from test.test_qwen3_kernels import (
        ref_add_rms_norm_,
        ref_qk_norm_rope,
        ref_rms_norm,
        ref_swiglu_,
    )

    model = _build_tiny_qwen3(seed=17, dtype=torch.float32, num_hidden_layers=3)
    for layer in model.model.layers:
        layer.mlp.act_fn = nn.SiLU()
    for mod in model.modules():
        if isinstance(mod, _TinyQwen3RMSNorm):
            mod.variance_epsilon = mod.eps
    adapter = Qwen3Adapter()
    tokens = torch.randint(0, model.config.vocab_size, (2, 11))
    pos_ids = torch.arange(5, 16, dtype=torch.long).unsqueeze(0).expand(2, -1)

    # Reference via hook-based fallback path.
    model.config._attn_implementation = "eager"
    ref_out: dict[int, AttentionBatch] = {}
    adapter.stream_layer_qk(model, tokens, lambda i, b: ref_out.__setitem__(i, b), position_ids=pos_ids)
    del model.config._attn_implementation

    # Non-offloading accelerate-style _hf_hook on a single device must keep the inline path active.
    class _FakeHFHook:
        def __init__(self, offload: bool) -> None:
            self.offload = offload
            self.weights_map = None

    model.model._hf_hook = _FakeHFHook(offload=False)

    # Inline PyTorch path: RoPE called once per layer (3, not 6); backbone.norm and last-layer tail skipped.
    rope_apply_calls = 0
    orig_apply = qwen3_mod.apply_rotary_pos_emb

    def spy_apply(*args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
        nonlocal rope_apply_calls
        rope_apply_calls += 1
        return orig_apply(*args, **kwargs)

    def forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("trailing module must not be invoked during inline Q/K capture")

    monkeypatch.setattr(qwen3_mod, "apply_rotary_pos_emb", spy_apply)
    orig_backbone_fwd = model.model.forward
    backbone_calls = 0

    def spy_backbone(*args: Any, **kwargs: Any) -> Tensor:
        nonlocal backbone_calls
        backbone_calls += 1
        return orig_backbone_fwd(*args, **kwargs)

    monkeypatch.setattr(model.model, "forward", spy_backbone)
    monkeypatch.setattr(model.model.norm, "forward", forbid)
    last_layer = model.model.layers[-1]
    monkeypatch.setattr(last_layer.self_attn.v_proj, "forward", forbid)
    monkeypatch.setattr(last_layer.self_attn.o_proj, "forward", forbid)
    monkeypatch.setattr(last_layer.post_attention_layernorm, "forward", forbid)
    monkeypatch.setattr(last_layer.mlp, "forward", forbid)

    inline_out: dict[int, AttentionBatch] = {}
    adapter.stream_layer_qk(model, tokens, lambda i, b: inline_out.__setitem__(i, b), position_ids=pos_ids)
    assert backbone_calls == 0
    assert rope_apply_calls == 3
    for idx in range(3):
        torch.testing.assert_close(inline_out[idx].queries, ref_out[idx].queries, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(inline_out[idx].keys, ref_out[idx].keys, atol=1e-5, rtol=1e-5)

    # Monkeypatched Triton kernel dispatch routes all four fused ops with exact call counts.
    counts = {"rms": 0, "add_rms": 0, "qk_rope": 0, "swiglu": 0}

    def fake_rms(x: Tensor, w: Tensor, eps: float) -> Tensor:
        counts["rms"] += 1
        return ref_rms_norm(x, w, eps)

    def fake_add_rms(r: Tensor, d: Tensor, w: Tensor, eps: float) -> Tensor:
        counts["add_rms"] += 1
        return ref_add_rms_norm_(r, d, w, eps)

    def fake_qk_rope(q: Tensor, k: Tensor, qw: Tensor, kw: Tensor, c: Tensor, s: Tensor, qe: float, ke: float) -> tuple[Tensor, Tensor]:
        counts["qk_rope"] += 1
        return ref_qk_norm_rope(q, k, qw, kw, c, s, qe, ke)

    def fake_swiglu(g: Tensor, u: Tensor) -> Tensor:
        counts["swiglu"] += 1
        return ref_swiglu_(g, u)

    monkeypatch.setattr(qwen3_mod, "can_use_triton_rms_norm", lambda *_a: True)
    monkeypatch.setattr(qwen3_mod, "can_use_triton_add_rms_norm", lambda *_a: True)
    monkeypatch.setattr(qwen3_mod, "can_use_triton_qk_norm_rope", lambda *_a: True)
    monkeypatch.setattr(qwen3_mod, "can_use_triton_swiglu", lambda *_a: True)
    monkeypatch.setattr(qwen3_mod, "triton_rms_norm", fake_rms)
    monkeypatch.setattr(qwen3_mod, "triton_add_rms_norm_", fake_add_rms)
    monkeypatch.setattr(qwen3_mod, "triton_qk_norm_rope", fake_qk_rope)
    monkeypatch.setattr(qwen3_mod, "triton_swiglu_", fake_swiglu)

    rope_apply_calls = 0
    fused_out: dict[int, AttentionBatch] = {}
    adapter.stream_layer_qk(model, tokens, lambda i, b: fused_out.__setitem__(i, b), position_ids=pos_ids)
    assert rope_apply_calls == 0
    assert counts == {"rms": 1, "add_rms": 4, "qk_rope": 3, "swiglu": 2}
    for idx in range(3):
        torch.testing.assert_close(fused_out[idx].queries, ref_out[idx].queries, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(fused_out[idx].keys, ref_out[idx].keys, atol=1e-5, rtol=1e-5)

    # Guardrail fallbacks: offloading hook, user forward hook, and sliding_window disable inline capture.
    fp = adapter.fingerprint(model)
    assert qwen3_mod._can_use_inline_qwen3_capture(model, model.model, fp) == torch.device("cpu")
    model.model._hf_hook = _FakeHFHook(offload=True)
    assert qwen3_mod._can_use_inline_qwen3_capture(model, model.model, fp) is None
    del model.model._hf_hook
    handle = model.model.layers[0].self_attn.register_forward_hook(lambda _m, _i, _o: None)
    try:
        assert qwen3_mod._can_use_inline_qwen3_capture(model, model.model, fp) is None
    finally:
        handle.remove()
    model.model.layers[0].self_attn.sliding_window = 4
    assert qwen3_mod._can_use_inline_qwen3_capture(model, model.model, fp) is None
