"""Independent checks for the reference-query distillation pipeline."""

import math

import pytest
import torch

from zha import ZHA, ZHAConfig
from zha.train import AttentionBatch, ReferenceTrainer, TrainingConfig, distillation_loss

def _router():
    router = ZHA(ZHAConfig(chunk_size=2, depth=3, num_references=2), kv_heads=2, head_dim=3, dtype=torch.float64)
    with torch.no_grad():
        router.reference_queries.copy_(torch.randn(2, 2, 3, generator=torch.Generator().manual_seed(17), dtype=torch.float64))
    return router

def _batch(seed, lengths):
    generator = torch.Generator().manual_seed(seed)
    return AttentionBatch(
        torch.randn(len(lengths), 3, max(lengths), 3, generator=generator, dtype=torch.float64),
        torch.randn(len(lengths), 2, max(lengths), 3, generator=generator, dtype=torch.float64),
        lengths=torch.tensor(lengths),
        head_to_kv=torch.tensor([1, 0, 1], dtype=torch.int32),
    )

def _dense_oracle(batch, refs):
    """Use direct raw-span tangents and sum actual token softmax probabilities."""
    totals = [refs.new_zeros(()) for _ in range(3)]
    counts = [0, 0, 0]
    scale = math.sqrt(3)
    for batch_index, length in enumerate(batch.lengths.tolist()):
        for head, kv_head in enumerate(batch.head_to_kv.tolist()):
            for cutoff in range(length):
                q = batch.queries[batch_index, head, cutoff].detach()
                visible = batch.keys[batch_index, kv_head, :cutoff + 1].detach()
                exact = visible @ q / scale
                weights = exact.softmax(dim=0)
                for index, width in enumerate((2, 4, 8)):
                    if cutoff <= width:
                        continue
                    target, predicted = [weights[0]], [exact[0]]
                    prior_end = 1 + (cutoff - 1) // width * width
                    for start in range(1, prior_end, width):
                        raw = visible[start:start + width]
                        points = refs[kv_head]
                        at_reference = points @ raw.T / scale
                        tangents = at_reference.logsumexp(-1) + (
                            at_reference.softmax(-1) * ((q - points) @ raw.T / scale)
                        ).sum(-1)
                        predicted.append(tangents.amax())
                        target.append(weights[start:start + width].sum())
                    target.append(weights[prior_end:].sum())
                    predicted.append(exact[prior_end:].logsumexp(dim=0))
                    target = torch.stack(target)
                    totals[index] = totals[index] + (target * (target.log() - torch.stack(predicted).log_softmax(0))).sum()
                    counts[index] += 1
    return torch.stack(totals), tuple(counts)

@pytest.mark.parametrize("query_tile,key_tile,node_tile", [(3, 3, 2), (32, 32, 32)])
def test_distillation_matches_dense_fp64_oracle(query_tile, key_tile, node_tile):
    router = _router()
    batch = _batch(35, [10, 5, 1, 0])
    batch.keys.requires_grad_()
    batch.queries.requires_grad_()
    ref = router.reference_queries
    expected, counts = _dense_oracle(batch, ref)
    result = distillation_loss(
        router, batch, TrainingConfig(query_tile_size=query_tile, key_tile_size=key_tile, node_tile_size=node_tile),
    )
    assert result.counts == counts == (27, 15, 3)
    torch.testing.assert_close(result.sums, expected, rtol=1e-11, atol=1e-12)
    expected_loss = (expected / expected.new_tensor(counts)).sum()
    expected_grad, = torch.autograd.grad(expected_loss, ref)
    actual_grad, key_grad, query_grad = torch.autograd.grad(result.loss, (ref, batch.keys, batch.queries), allow_unused=True)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-10, atol=1e-12)
    assert key_grad is None
    assert query_grad is None

def test_staged_step_weights_unequal_microbatches_by_eligible_counts():
    batches = [_batch(22, [10, 4]), _batch(29, [6])]
    router = _router()
    config = TrainingConfig(query_tile_size=3, key_tile_size=5)
    trainer = ReferenceTrainer(router, config)
    expected_parts = [distillation_loss(router, batch, config) for batch in batches]
    counts = tuple(sum(values) for values in zip(*(part.counts for part in expected_parts), strict=True))
    sums = torch.stack([part.sums for part in expected_parts]).sum(0)
    expected = (sums / sums.new_tensor(counts)).sum()
    expected_gradient, = torch.autograd.grad(expected, router.reference_queries)
    before = router.reference_queries.detach().clone()
    result = trainer.step(iter(batches))
    assert result.counts == counts
    torch.testing.assert_close(result.loss, expected, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(router.reference_queries.grad, expected_gradient, rtol=1e-10, atol=1e-12)
    assert not torch.equal(before, router.reference_queries)

def test_absent_levels_are_zero_and_empty_updates_are_rejected():
    router = _router()
    result = distillation_loss(router, _batch(44, [4]))
    assert result.counts == (3, 0, 0)
    assert result.per_level[1:].tolist() == [0.0, 0.0]
    short = _batch(46, [3, 2, 0])
    empty = distillation_loss(router, short)
    assert empty.counts == (0, 0, 0)
    assert empty.loss.item() == 0.0
    trainer = ReferenceTrainer(router)
    with pytest.raises(ValueError, match="eligible query"):
        trainer.step([short])
    assert trainer.completed_steps == 0
    assert not trainer.optimizer.state

def test_checkpoint_reproduces_next_batch_and_optimizer_update(tmp_path):
    config = TrainingConfig(steps=5, warmup_steps=1, query_tile_size=4)
    trainer = ReferenceTrainer(_router(), config)
    trainer.step([_batch(19, [10, 5])])
    checkpoint = tmp_path / "router.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(999)
        trainer.save_checkpoint(checkpoint, data_state={"cursor": 2})
        next_seed = torch.randint(10000, ()).item()
        expected = trainer.step([_batch(next_seed, [9, 6])])
        resumed = ReferenceTrainer(_router(), config)
        assert resumed.load_checkpoint(checkpoint) == {"cursor": 2}
        assert torch.randint(10000, ()).item() == next_seed
        actual = resumed.step([_batch(next_seed, [9, 6])])

    assert trainer.completed_steps == resumed.completed_steps == 2
    torch.testing.assert_close(actual.sums, expected.sums, rtol=0, atol=0)
    torch.testing.assert_close(resumed.router.reference_queries, trainer.router.reference_queries, rtol=0, atol=0)
    torch.testing.assert_close(resumed.optimizer.state_dict(), trainer.optimizer.state_dict(), rtol=0, atol=0)

def test_frozen_synthetic_teacher_improves_held_out_kl():
    keys = torch.tensor([0, -3, 2, -4, 3, -2, 1, -2, 3], dtype=torch.float64).view(1, 1, -1, 1)
    router = ZHA(ZHAConfig(chunk_size=2, depth=2, num_references=1), kv_heads=1, head_dim=1, dtype=torch.float64)
    with torch.no_grad():
        router.reference_queries.zero_()
    trainer = ReferenceTrainer(router, TrainingConfig(steps=24, warmup_steps=2, learning_rate=0.08))
    train = AttentionBatch(torch.ones_like(keys), keys)
    held_out = AttentionBatch(torch.full_like(keys, 0.9), keys.roll(1, dims=2))
    initial = trainer.evaluate([held_out]).loss
    for _ in range(trainer.config.steps):
        trainer.step([train])
    final = trainer.evaluate([held_out]).loss
    assert final < initial * 0.3
    assert trainer.optimizer.param_groups[0]["lr"] == pytest.approx(0.0008)

def test_streaming_update_releases_captures_and_preserves_gradients():
    import weakref

    from zha.train import eligibility_counts

    router = _router()
    config = TrainingConfig(query_tile_size=3, node_tile_size=2)
    expected = ReferenceTrainer(_router(), config)
    lengths = [[10, 4], [6]]
    test_batches = [_batch(seed, sizes) for seed, sizes in zip((22, 29), lengths, strict=True)]
    baseline = expected.step(test_batches)
    trainer = ReferenceTrainer(router, config)
    counts = eligibility_counts(((length, 3) for sizes in lengths for length in sizes), router.config)

    def captures():
        first = _batch(22, lengths[0])
        storage = weakref.ref(first.keys.untyped_storage())
        yield first
        del first
        assert storage() is None
        assert router.reference_queries.grad is not None
        yield _batch(29, lengths[1])

    actual = trainer.step(captures(), eligible_counts=counts)
    assert actual.counts == baseline.counts
    torch.testing.assert_close(actual.sums, baseline.sums, rtol=0, atol=0)
    torch.testing.assert_close(router.reference_queries, expected.router.reference_queries, rtol=0, atol=0)
    before = router.reference_queries.detach().clone()
    with pytest.raises(ValueError, match="observed eligibility"):
        trainer.step(iter(test_batches), eligible_counts=(counts[0] + 1, *counts[1:]))
    assert trainer.completed_steps == 1
    torch.testing.assert_close(before, router.reference_queries, rtol=0, atol=0)

def test_live_fp32_captures_train_inside_and_outside_inference_mode():
    config = ZHAConfig(chunk_size=2, depth=2, num_references=2)
    router = ZHA(config, kv_heads=2, head_dim=3)
    trainer = ReferenceTrainer(router, TrainingConfig(node_tile_size=2))
    with torch.inference_mode():
        batch = _batch(22, [10, 4])
        live = AttentionBatch(
            batch.queries.float(), batch.keys.float(), lengths=batch.lengths, head_to_kv=batch.head_to_kv,
        )
        expected = trainer.step([live])
    actual = trainer.step([live])
    assert live.queries.is_inference() and live.head_to_kv.is_inference()
    assert torch.isfinite(expected.loss) and torch.isfinite(actual.loss)
    assert trainer.completed_steps == 2

def test_evaluation_rejects_a_split_with_no_eligible_queries():
    trainer = ReferenceTrainer(_router())
    for split in ([], [_batch(29, [1, 2, 3])]):
        with pytest.raises(ValueError, match="evaluation requires"):
            trainer.evaluate(split)
    partial = trainer.evaluate([_batch(29, [6, 3])])
    assert partial.counts == (9, 3, 0)
    assert partial.per_level[-1] == 0

def test_cli_logs_token_budget_and_stops_at_manifest_end(tmp_path, capsys, monkeypatch):
    import json

    from zha.train_cli import main

    entries = []
    for index, lengths in enumerate(([9, 4], [5], [4])):
        batch = _batch(101 + index, lengths)
        path = tmp_path / f"{index}.pt"
        torch.save(vars(batch), path)
        entries.append({"path": path.name, "valid_lengths": lengths, "query_heads": 3})
    manifest, target = tmp_path / "captures.json", tmp_path / "refs.pt"
    manifest.write_text(json.dumps({"model_revision": "teacher@rev", "layer": "23", "captures": entries}))
    args = [
        "--train", str(manifest), "--checkpoint", str(target),
        "--chunk-size", "2", "--depth", "3", "--steps", "5", "--tokens-per-update", "14",
    ]
    run_step = ReferenceTrainer.step

    def stop_after_one(trainer, batches, **kwargs):
        if trainer.completed_steps:
            raise InterruptedError("simulated interruption")
        return run_step(trainer, batches, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ReferenceTrainer, "step", stop_after_one)
        with pytest.raises(InterruptedError, match="simulated interruption"):
            main(args)
    saved = torch.load(target, weights_only=True)["data_state"]
    assert (saved["cursor"], saved["cumulative_train_tokens"]) == (2, 18)
    main(args + ["--resume"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [row["valid_tokens"] for row in rows] == [18, 4]
    assert [row["cumulative_train_tokens"] for row in rows] == [18, 22]
    assert rows[-1]["per_level"][1:] == [None, None]
    state = torch.load(target, weights_only=True)["data_state"]
    assert (state["cursor"], state["cumulative_train_tokens"]) == (3, 22)
    main(args + ["--resume"])
    assert capsys.readouterr().out == ""

def test_node_blocks_preserve_tied_reference_gradients():
    router = _router()
    with torch.no_grad():
        router.reference_queries[:, 1].copy_(router.reference_queries[:, 0])
    batch = _batch(59, [10, 5])
    refs = router.reference_queries
    blocked = distillation_loss(router, batch, TrainingConfig(node_tile_size=1)).loss
    unblocked = distillation_loss(router, batch, TrainingConfig(node_tile_size=32)).loss
    blocked_grad, = torch.autograd.grad(blocked, refs)
    unblocked_grad, = torch.autograd.grad(unblocked, refs)
    torch.testing.assert_close(blocked, unblocked, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(blocked_grad, unblocked_grad, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(blocked_grad[:, 0], blocked_grad[:, 1], rtol=0, atol=0)

def _rotate_references(queries, positions):
    angles = 0.13 * positions[:, None, :, None, None].to(queries.dtype)
    even, odd = queries[..., ::2], queries[..., 1::2]
    return torch.stack((even * angles.cos() - odd * angles.sin(), even * angles.sin() + odd * angles.cos()), dim=-1).flatten(-2)

def test_rope_distillation_matches_autograd_and_gradcheck():
    generator = torch.Generator().manual_seed(73)
    queries = torch.randn(2, 3, 10, 4, generator=generator, dtype=torch.float64)
    keys = torch.randn(2, 2, 10, 4, generator=generator, dtype=torch.float64)
    positions = torch.stack((torch.arange(10) * 2 + 5, torch.arange(10) * 3 + 17))
    batch = AttentionBatch(queries, keys, lengths=torch.tensor([10, 5]), positions=positions, head_to_kv=torch.tensor([1, 0, 1]))
    config = ZHAConfig(chunk_size=2, depth=3, num_references=2)
    router = ZHA(config, kv_heads=2, head_dim=4, dtype=torch.float64)
    staged = ZHA(config, kv_heads=2, head_dim=4, dtype=torch.float64)
    with torch.no_grad():
        staged.reference_queries.copy_(router.reference_queries)

    small_tiles = TrainingConfig(query_tile_size=3, key_tile_size=3, node_tile_size=2)
    direct = distillation_loss(router, batch, TrainingConfig(query_tile_size=32, key_tile_size=32, node_tile_size=32), rotate_queries=_rotate_references)
    expected_grad, = torch.autograd.grad(direct.loss, router.reference_queries)
    trainer = ReferenceTrainer(staged, small_tiles, rotate_queries=_rotate_references)
    actual = trainer.step([batch])
    assert actual.counts == direct.counts
    torch.testing.assert_close(actual.sums, direct.sums, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(staged.reference_queries.grad, expected_grad, rtol=1e-10, atol=1e-12)

    def loss_fn(refs):
        probe = ZHA(config, kv_heads=2, head_dim=4, dtype=torch.float64)
        probe._parameters["reference_queries"] = refs
        return distillation_loss(probe, batch, small_tiles, rotate_queries=_rotate_references).loss

    refs_in = router.reference_queries.detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(loss_fn, (refs_in,), eps=1e-6, atol=1e-5, rtol=1e-4)

def test_step_rejects_frozen_references_and_save_creates_parent_dir(tmp_path):
    router = _router()
    trainer = ReferenceTrainer(router)
    router.reference_queries.requires_grad_(False)
    with pytest.raises(ValueError, match="require gradients"):
        trainer.step([_batch(7, [6])])
    router.reference_queries.requires_grad_(True)
    nested = tmp_path / "nested" / "dir" / "router.pt"
    trainer.save_checkpoint(nested, data_state={"cursor": 0})
    assert nested.is_file()
    resumed = ReferenceTrainer(_router())
    assert resumed.load_checkpoint(nested) == {"cursor": 0}

def test_cli_handles_short_captures_and_completed_resume_with_validation(tmp_path, capsys):
    import json

    from zha.train_cli import main

    entries = []
    for index, lengths in enumerate(([3], [5], [3])):
        batch = _batch(201 + index, lengths)
        path = tmp_path / f"{index}.pt"
        torch.save(vars(batch), path)
        entries.append({"path": path.name, "valid_lengths": lengths, "query_heads": 3})
    train_manifest = tmp_path / "train.json"
    train_manifest.write_text(json.dumps({"model_revision": "teacher@rev", "layer": "0", "captures": entries}))
    val_manifest = tmp_path / "val.json"
    val_manifest.write_text(json.dumps({"model_revision": "teacher@rev", "layer": "0", "captures": [entries[1]]}))
    target = tmp_path / "nested" / "refs.pt"
    args = [
        "--train", str(train_manifest), "--validation", str(val_manifest),
        "--checkpoint", str(target), "--chunk-size", "2", "--depth", "2",
        "--steps", "5", "--tokens-per-update", "2",
    ]
    main(args)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [(row["split"], row["step"]) for row in rows] == [("validation", 0), ("train", 1), ("validation", 1)]
    assert rows[1]["valid_tokens"] == 8
    assert rows[1]["cumulative_train_tokens"] == 8

    main(args + ["--resume"])
    assert capsys.readouterr().out == ""

def test_cli_rejects_positions_and_missing_resume_checkpoint(tmp_path):
    import json

    from zha.train_cli import main

    batch = _batch(301, [5])
    with_pos = AttentionBatch(batch.queries, batch.keys, lengths=batch.lengths, positions=torch.arange(5), head_to_kv=batch.head_to_kv)
    pos_path = tmp_path / "pos.pt"
    torch.save(vars(with_pos), pos_path)
    pos_manifest = tmp_path / "pos.json"
    pos_manifest.write_text(json.dumps({
        "model_revision": "teacher@rev", "layer": "0",
        "captures": [{"path": pos_path.name, "valid_lengths": [5], "query_heads": 3}],
    }))
    with pytest.raises(ValueError, match="includes positions"):
        main(["--train", str(pos_manifest), "--checkpoint", str(tmp_path / "out.pt"), "--chunk-size", "2", "--depth", "1"])

    with pytest.raises(SystemExit):
        main(["--train", str(pos_manifest), "--checkpoint", str(tmp_path / "missing.pt"), "--resume"])

    short_path = tmp_path / "short.pt"
    torch.save(vars(_batch(302, [3])), short_path)
    short_manifest = tmp_path / "short.json"
    short_manifest.write_text(json.dumps({
        "model_revision": "teacher@rev", "layer": "0",
        "captures": [{"path": short_path.name, "valid_lengths": [3], "query_heads": 3}],
    }))
    with pytest.raises(SystemExit):
        main(["--train", str(short_manifest), "--checkpoint", str(tmp_path / "out2.pt"), "--chunk-size", "2", "--depth", "1"])

def test_boundary_length_document_with_unused_upper_level_trains_cleanly():
    # Length 5 with C=2 builds level 2 ([1..4]) with zero strictly-past L2 queries.
    router = _router()
    staged = _router()
    batch = _batch(401, [5])
    direct = distillation_loss(router, batch)
    assert direct.counts == (6, 0, 0)
    expected_grad, = torch.autograd.grad(direct.loss, router.reference_queries)
    trainer = ReferenceTrainer(staged)
    actual = trainer.step([batch])
    assert actual.counts == (6, 0, 0)
    torch.testing.assert_close(actual.sums, direct.sums, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(staged.reference_queries.grad, expected_grad, rtol=1e-10, atol=1e-12)

def test_evaluate_and_cli_reject_nonfinite_validation_with_capture_path(tmp_path):
    import json

    from zha.train_cli import _log, main

    good = _batch(501, [6])
    bad = _batch(502, [6])
    bad.keys[0, 0, 2, 0] = float("nan")
    trainer = ReferenceTrainer(_router())
    with pytest.raises(ValueError, match=r"evaluation distillation loss must be finite \(batch 1\)"):
        trainer.evaluate([good, bad])

    good_path, bad_path = tmp_path / "val_good.pt", tmp_path / "val_bad.pt"
    torch.save(vars(good), good_path)
    torch.save(vars(bad), bad_path)
    train_manifest = tmp_path / "train.json"
    train_manifest.write_text(json.dumps({
        "model_revision": "teacher@rev", "layer": "0",
        "captures": [{"path": good_path.name, "valid_lengths": [6], "query_heads": 3}],
    }))
    val_manifest = tmp_path / "val.json"
    val_manifest.write_text(json.dumps({
        "model_revision": "teacher@rev", "layer": "0",
        "captures": [
            {"path": good_path.name, "valid_lengths": [6], "query_heads": 3},
            {"path": bad_path.name, "valid_lengths": [6], "query_heads": 3},
        ],
    }))
    with pytest.raises(ValueError, match=r"nonfinite validation loss in capture .*val_bad\.pt"):
        main([
            "--train", str(train_manifest), "--validation", str(val_manifest),
            "--checkpoint", str(tmp_path / "refs.pt"), "--chunk-size", "2", "--depth", "1",
        ])

    from zha.train import DistillationMetrics

    with pytest.raises(ValueError, match="not JSON compliant"):
        _log("validation", 0, DistillationMetrics(torch.tensor([float("nan")]), (1,)), 6, 0)

@pytest.mark.parametrize("query_tile,key_tile,node_tile", [(2, 2, 1), (4, 3, 2), (32, 32, 32)])
def test_contiguous_gqa_staged_matches_autograd_across_tiles(query_tile, key_tile, node_tile):
    generator = torch.Generator().manual_seed(607)
    batch = AttentionBatch(
        torch.randn(2, 6, 15, 3, generator=generator, dtype=torch.float64),
        torch.randn(2, 2, 15, 3, generator=generator, dtype=torch.float64),
        lengths=torch.tensor([15, 9]),
    )
    direct_router = _router()
    staged_router = _router()
    direct = distillation_loss(direct_router, batch, TrainingConfig(query_tile_size=32, key_tile_size=32, node_tile_size=32))
    expected_grad, = torch.autograd.grad(direct.loss, direct_router.reference_queries)
    cfg = TrainingConfig(query_tile_size=query_tile, key_tile_size=key_tile, node_tile_size=node_tile)
    trainer = ReferenceTrainer(staged_router, cfg)
    actual = trainer.step([batch])
    assert actual.counts == direct.counts
    torch.testing.assert_close(actual.sums, direct.sums, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(staged_router.reference_queries.grad, expected_grad, rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize("num_refs", [1, 4])
@pytest.mark.parametrize("lengths", [None, [13, 13, 13], [13, 9, 13]])
@pytest.mark.parametrize("custom_map", [False, True])
def test_batched_analytical_gradients_match_direct_autograd(num_refs, lengths, custom_map):
    gen = torch.Generator().manual_seed(701 + num_refs)
    q = torch.randn(3, 6, 13, 4, generator=gen, dtype=torch.float64)
    k = torch.randn(3, 2, 13, 4, generator=gen, dtype=torch.float64)
    head_to_kv = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.int32) if custom_map else None
    batch = AttentionBatch(
        q,
        k,
        lengths=torch.tensor(lengths) if lengths is not None else None,
        head_to_kv=head_to_kv,
    )
    ref_init = torch.randn(2, num_refs, 4, generator=torch.Generator().manual_seed(709), dtype=torch.float64)
    zha_cfg = ZHAConfig(chunk_size=2, depth=3, num_references=num_refs)

    direct_router = ZHA(zha_cfg, kv_heads=2, head_dim=4, dtype=torch.float64)
    staged_router = ZHA(zha_cfg, kv_heads=2, head_dim=4, dtype=torch.float64)
    with torch.no_grad():
        direct_router.reference_queries.copy_(ref_init)
        staged_router.reference_queries.copy_(ref_init)

    direct = distillation_loss(direct_router, batch, TrainingConfig(query_tile_size=32, key_tile_size=32, node_tile_size=32))
    expected_grad, = torch.autograd.grad(direct.loss, direct_router.reference_queries)

    trainer = ReferenceTrainer(staged_router, TrainingConfig(query_tile_size=3, key_tile_size=4, node_tile_size=2))
    actual = trainer.step([batch])
    assert actual.counts == direct.counts
    torch.testing.assert_close(actual.sums, direct.sums, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(staged_router.reference_queries.grad, expected_grad, rtol=1e-10, atol=1e-12)
