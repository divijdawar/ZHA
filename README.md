# ZHA

## Train reference queries from captures

The trainer consumes attention-input Q/K tensors from a caller-provided frozen
teacher. Save each capture with **torch.save** as a dictionary containing
**queries** of shape **[B,Hq,T,D]** and **keys** of shape **[B,Hkv,T,D]**. An optional
integer **lengths** vector of shape **[B]** excludes right padding. Each row
contains a single document. The optional **head_to_kv** vector of shape **[Hq]**
sets an explicit query-head to KV-head map.

For plain scaled dot-product attention, use a JSON manifest for each split.
Capture paths resolve relative to the manifest. Include the model revision and
layer identifier, plus the valid length of each row and the query head count
of each capture.

~~~json
{
  "model_revision": "teacher@revision",
  "layer": "23",
  "captures": [
    {"path": "capture-000.pt", "valid_lengths": [2048], "query_heads": 32}
  ]
}
~~~

~~~sh
PYTHONPATH=src uv run --locked python -m zha.train \
  --train captures/train.json --validation captures/validation.json \
  --device cuda --chunk-size 256 --depth 1 --references 16 \
  --checkpoint references.pt --steps 100 --tokens-per-update 524288
~~~

Updates consume whole captures until the valid-token target or the end of
the manifest. The default is one epoch. Use **--epochs** to repeat the dataset
explicitly. The CLI loads one capture at a time, logs actual and cumulative
valid-token counts, and saves the next cursor after each optimizer update.
Repeat the command with **--resume** and the same manifest and schedule.

**--node-tile-size** bounds the number of student nodes scored at once.
**--key-tile-size** controls teacher keys. Unobserved levels appear as
**null** in the JSON logs.

For RoPE, use the Python API with a reference-rotation callback. Supply Q/K
after the teacher's native normalization and positional encoding, plus its
native **positions** in each **AttentionBatch**.

~~~python
from zha import ZHA, ZHAConfig
from zha.train import AttentionBatch, ReferenceTrainer, TrainingConfig

router = ZHA(ZHAConfig(chunk_size=256, depth=1), kv_heads=8, head_dim=128)
trainer = ReferenceTrainer(router, TrainingConfig(), rotate_queries=rotate_references)
metrics = trainer.step([AttentionBatch(queries, keys, lengths=lengths, positions=positions)])
~~~

The chunk objective uses real token zero as an exact sink bucket and pools
the visible current chunk exactly. Each eligible level is normalized over
its query heads and positions across the update. The trainer uses the native
scaled dot-product objective. Architectures with additive attention logits
or a virtual sink need a score adapter before their captures can be used for
native-attention distillation.
