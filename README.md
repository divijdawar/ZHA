# ZHA

PyTorch implementation of **Zyphra Hierarchical Attention** ([arXiv:2610.42112v2](https://arxiv.org/html/2610.42112v2)).

## Train `Qwen/Qwen3-4B-Instruct-2507` Routers

Requires `transformers>=4.51.0`, `datasets`, and `accelerate` in addition to PyTorch.

~~~sh
# Fast 2K synthetic smoke test
PYTHONPATH=src:. python examples/train_qwen3_4b.py \
  --mode smoke --preset qwen3_4b_wide --mixture synthetic \
  --output-dir runs/smoke

# 8K pilot on the paper-correlated mid-training mixture
# (FineWeb-Edu + PG-19 + OpenMathReasoning + rStar-Coder)
PYTHONPATH=src:. python examples/train_qwen3_4b.py \
  --mode pilot --preset qwen3_4b_wide --mixture paper_midtrain \
  --microbatch-size 4 --output-dir runs/qwen3_4b_wide_pilot

# Full 32K paper recipe (1,900 updates, ~1B tokens)
PYTHONPATH=src:. python examples/train_qwen3_4b.py \
  --mode paper --preset qwen3_4b_deep --mixture paper_midtrain \
  --output-dir runs/qwen3_4b_deep_32k
~~~

Resume any interrupted run with `--resume <output-dir>/trainer_latest.pt`.

## Model-Independent Python Distillation API

For custom models or single-layer distillation, pass post-norm, post-RoPE `Q/K`
tensors along with native `positions` and the backbone's reference-rotation
callback:

~~~python
from zha import ZHA, ZHAConfig
from zha.train import AttentionBatch, ReferenceTrainer, TrainingConfig

router = ZHA(ZHAConfig(chunk_size=256, depth=1), kv_heads=8, head_dim=128)
trainer = ReferenceTrainer(router, TrainingConfig(), rotate_queries=rotate_references)
metrics = trainer.step([AttentionBatch(queries, keys, lengths=lengths, positions=positions)])
~~~

The chunk objective uses real token zero as an exact sink bucket and pools the
visible current chunk exactly. Each eligible level is normalized over its query
heads and positions across the update.

## Tests

~~~sh
env -u PYTHONPATH uv run --locked python -m pytest -q -rs
~~~
