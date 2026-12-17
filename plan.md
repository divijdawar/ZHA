# ZHA initial implementation plan

## 1. Goal and fixed scope

**Canonical plan:** /Users/divij/desktop/cuda/ZHA/plan.md. Keep all project source, configuration, tests, and documentation in this repository.

Build a correct, reproducible ZHA implementation in PyTorch using Qwen3-4B-Instruct-2507 first. Validate training, correctness, generation, quality, and speed on that model before adapting the implementation to the paper's Qwen3.6-35B-A3B. Reuse existing attention kernels where their interfaces support the required semantics.

The first release includes reference-query training, correctness tests, end-to-end generation, quality evaluation, and measured performance for **both prefill and decode**. Architecture experiments, custom ZHA kernels, and a performance optimization campaign are outside this release.

| Stage | Target | Role and integration |
|---|---|---|
| 1: initial implementation | Qwen/Qwen3-4B-Instruct-2507 | Primary development and validation target. Replace attention in all 36 layers while preserving projections, Q/K normalization, native RoPE, and output projections. |
| 2: paper model | Qwen/Qwen3.6-35B-A3B | Start after Stage 1 passes. Replace its 10 full-attention layers; preserve the other mixers, partial RoPE, attention gates, and MoE. |
| Optional after Stage 2 | nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 | NoPE/hybrid compatibility study; not a prerequisite for either Qwen milestone. |

Read dimensions and layer types from pinned model configurations. Qwen3-4B has 36 attention layers, 32 query heads, eight KV heads, and head dimension 128. Qwen3.6-35B-A3B's full-attention layers use 16 query heads, two KV heads, and head dimension 256. [Qwen3-4B configuration](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/config.json), [Qwen3.6 configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json).

Stage 1 progression: native dense baseline -> no-pruning ZHA -> sparse ZHA -> reference-query pilot -> quality and speed evaluation. Develop both prefill and decode on the 4B model. Begin with short smoke cases, train the first pilot at 8K, and make 32K the initial context-validation ceiling. Keep the core tree/routing code model-independent and implement separate model adapters.

Only migrate to Qwen3.6 after Stage 1 correctness, pilot-training, and evaluation gates pass. Initialize and train new reference queries for each backbone; do not load the 4B router checkpoint into Qwen3.6.

Primary CUDA hardware remains H100/H200. Start with batch-one, single-GPU execution where measured memory permits. GPU count is not yet allocated, so resource sizing precedes longer-context runs and Stage 2.

## 2. Implementation

### A. Establish the environment and resource requirements

Create an installable `zha` package with separate components for mathematical operations, tree/cache state, model adapters, training, evaluation, and benchmarking.

Maintain a CPU-capable reference environment and a locked Linux/CUDA environment. Start compatibility checks with Popcorn 0.1.1’s declared PyTorch 2.13.0 and Triton 3.7.1 requirements. Pin Transformers, FlashAttention, model revisions, and dataset revisions in the resulting lock and run manifests. Do not install every Popcorn backend extra together. [Popcorn dependency declarations](https://github.com/tilde-research/popcorn/blob/main/pyproject.toml).

Implement an environment check that records:

- GPU model, memory, compute capability, driver, CUDA runtime, and topology.
- Python, PyTorch, Transformers, Popcorn, and attention-library versions.
- Availability of native attention kernels in Stage 1; add non-ZHA mixer checks for Qwen3.6 in Stage 2. Mark hybrid-only checks as not applicable for Qwen3-4B.
- Whether each requested attention backend actually executes successfully.

Add a memory estimator covering weights, native model state, raw KV, summaries, temporary routing tensors, gathered KV, and activations.

For a sequence with \(T\) valid tokens, excluding the sink from tree construction:

\[
N_\ell=\left\lfloor\frac{T-1}{C^\ell}\right\rfloor.
\]

For \(A\) attention layers:

\[
M_{\mathrm{KV}}
=
A B T H_{\mathrm{KV}}(d_k+d_v)s_{\mathrm{KV}},
\]

\[
M_{\mathrm{tree}}
=
A B H_{\mathrm{KV}}R
\sum_{\ell=1}^{L}N_\ell
(d_k s_{\mathrm{summary}}+s_{\mathrm{bias}}).
\]

Initial batch-one estimates are below. Qwen3-4B has smaller weights but substantially more full-attention KV heads across layers, so size its caches independently.

| Component | Qwen3-4B, 32,768 tokens | Qwen3-4B, 262,144 tokens | Qwen3.6-35B-A3B, 262,144 tokens |
|---|---:|---:|---:|
| Approximate frozen BF16 weights | 7.5 GiB | 7.5 GiB | 64.6 GiB |
| Raw KV across full-attention layers | 4.5 GiB | 36.0 GiB | 5.0 GiB |
| C4/L6/R16 summaries, FP32 keys and biases | 24.2 GiB | 193.4 GiB | 26.8 GiB |
| C256/L1/R16 summaries, FP32 keys and biases | 0.28 GiB | 2.27 GiB | 0.31 GiB |

These estimates exclude activations, native mixer state, workspaces, and allocator overhead. Validate them against actual allocations. The deep geometry's 256K FP32 summary cache is outside the initial single-GPU milestone.

Use C256/L1/R16 first, then validate C4/L6/R16 at 8K before extending to 16K and 32K. Keep Stage 1 single-GPU when it fits; reduce the context or batch size when it does not.

For Stage 2, distribute model layers across GPUs when necessary, keeping each layer's tree on that layer's device. Execution supports one node; distributed tensor-parallel ZHA is deferred.

### B. Define the reference operations and interfaces

Use canonical logical layouts:

| Object | Layout |
|---|---|
| Queries | `[batch, query_heads, queries, head_dim]` |
| Raw K/V | `[batch, kv_heads, tokens, head_dim]` |
| Summary keys at level \(\ell\) | `[batch, kv_heads, nodes_l, references, head_dim]` |
| Summary biases | `[batch, kv_heads, nodes_l, references]` |

Keep references, summary keys, biases, routing scores, and reductions in FP32 initially. Use FP64 for small correctness oracles. Native model Q/K/V remain BF16.

Expose the minimum public interfaces:

```python
build_tree(keys, positions, references, valid_lengths, config) -> TreeState
append_tree(state, new_keys, new_positions, references) -> TreeState
route(queries, query_positions, state, config) -> Selection
sparse_attention(queries, keys, values, selection, backend) -> Tensor
```

`Selection` stores flattened token indices and row offsets for independent `(batch, query_position, query_head)` rows. Never allocate a full `[T, T]` attention mask in the scalable implementation.

`ZHAConfig` includes chunk size, depth, reference count, routing threshold, backend, and workspace limits. Validate \(C\ge2\), \(L\ge1\), \(R\ge1\), and \(0<p\le1\). Reserve `p=1` as an explicit no-pruning correctness mode.

### C. Implement summary construction

Represent each node using \(R\) affine mass estimates. For child summaries \((k_{c,r},b_{c,r})\), evaluate the parent reference \(q_{P,r}\):

\[
u_{c,r}
=
q_{P,r}^{\top}k_{c,r}/\sqrt d+b_{c,r},
\qquad
w_{c,r}=\operatorname{softmax}_{c}(u_{c,r}),
\]

\[
k_{P,r}=\sum_c w_{c,r}k_{c,r},
\qquad
b_{P,r}
=
-\sum_cw_{c,r}\log w_{c,r}
+\sum_cw_{c,r}b_{c,r}.
\]

Raw keys enter with zero bias. Merge children independently for each reference; do not normalize across references. Score nodes using

\[
s(q,P)=\max_r\left(q^\top k_{P,r}/\sqrt d+b_{P,r}\right).
\]

Rotate references using the backbone’s positional transformation at each node’s final position. Evaluating child affine functions at the parent reference incorporates the required positional correction. Share references across levels within each layer/KV group. [Paper §III](https://arxiv.org/html/2610.42112v2#S3).

Implement bulk construction and incremental append using the same primitive. Append only newly completed nodes and propagate completed groups upward.

### D. Implement causal routing and attention

Follow the paper’s traversal rules: independent routing per query head, adaptive top-p over the current candidates, inclusion of parentless complete nodes, and unconditional retention of the sink and visible current-chunk keys. Final attention uses original K/V. [Paper §III-C](https://arxiv.org/html/2610.42112v2#S3.SS3).

Implementation details:

- Sort by descending score, breaking ties by ascending node index.
- Include the node that crosses the cumulative probability threshold.
- Handle empty frontiers before sufficient keys have accumulated.
- Deduplicate final token indices and order them by original position.
- In `p=1` mode, explicitly retain every candidate; avoid cumulative-sum rounding accidentally pruning nodes.
- Preserve independent attention masks for heads sharing a KV tree.
- Treat padding as invalid throughout construction, routing, and attention.

For prefill, a summary is usable only when its entire span is visible to that query. A tree built from a complete prompt must never expose future-token information through summaries.

Process prefill in query tiles and release routing selections after producing each tile’s output. Initial workspace defaults:

- Query tile: 32 positions.
- Node-scoring block: 1,024 nodes.
- Maximum gathered K/V payload: 512 MiB per device.
- Split flattened query/head rows further when needed to meet the payload limit.

Stream over references or node blocks when scoring would otherwise create a large `[queries, heads, nodes, references]` intermediate.

### E. Reuse existing attention kernels

Provide three attention paths:

1. **Mathematical reference:** explicit FP32/FP64 attention over selected K/V.
2. **PyTorch SDPA:** default implementation path.
3. **Direct FlashAttention-3:** packed variable-length attention on Hopper.

For the direct FlashAttention adapter, represent each query/head row as an independent one-query sequence. Pack its selected K/V and supply separate query and KV cumulative offsets. This duplicates shared K/V loads initially but preserves the intended masks.

Apply original positional transformations before packing. Since selected keys are already filtered for visibility, use noncausal attention on the packed sequences. Do not use packed indices as positional indices.

Popcorn’s current attention wrappers expose matching query/KV sequence lengths and shared offsets, so they do not directly express this sparse decode operation. Use Popcorn for compatible operations and baselines; use direct library calls for unequal query/KV lengths. [Popcorn attention wrapper](https://github.com/tilde-research/popcorn/blob/main/src/popcorn/kernels/attn_varlen.py), [FlashAttention interface](https://github.com/Dao-AILab/flash-attention/blob/849f660f73b176e5ad5670e7f822c7fa9f3eaf8b/hopper/flash_attn_interface.py).

A forced backend must fail clearly when unsupported. Automatic selection may fall back, but must record the backend actually used. Do not silently present a fallback as accelerated execution.

### F. Integrate with Transformers and generation

Implement the Qwen3 attention adapter first, replacing attention in all 36 layers while preserving projection weights, Q/K normalization, scaling, native positional handling, and output projection. Discover layers from the model configuration; do not apply the paper model's 10-layer replacement count to Qwen3-4B.

Add a separate Qwen3.6 adapter in Stage 2 that also preserves attention output gating and hybrid-layer behavior. Keep shared mathematical operations separate from model-specific projections, positional transformations, cache handling, and generation configuration.

Add request-owned ZHA state alongside the native KV cache in Stage 1, then support the native hybrid cache in Stage 2:

- Maintain raw KV through the native cache.
- Store trees and append progress per affected layer.
- Update native KV exactly once per forward call.
- Support full prefill, chunked prefill, single-token decode, cache reset, and batch reordering.
- Keep tree state out of model-global mutable variables.

Support text-only greedy and sampled generation initially. Use each model's own tokenizer and chat template. Qwen3-4B-Instruct-2507 is non-thinking: do not inject thinking blocks or carry over Qwen3.6 thinking-mode settings. For sampled 4B fixtures, start with temperature 0.7, sampling top-p 0.8, and top-k 20; keep these settings distinct from the ZHA routing threshold. Record the later model's native protocol separately. [Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

Reject unsupported beam search, speculative decoding, and cache eviction explicitly.

Compute only required next-token logits during generation and latency tests. For NLL evaluation, project hidden states into vocabulary logits in bounded chunks.

### G. Train the reference queries

Keep the frozen backbone on its native dense-attention path during distillation. Capture detached Q/K and train local router objectives; routing decisions are outside the gradient path. The loss compares true pooled attention mass with predicted chunk probabilities across levels. [Author explanation of distillation](https://zyphra.com/our-work/zyphra-hierarchical-attention).

Use these presets:

| Preset | Chunk size | Depth | References | Initial inference threshold |
|---|---:|---:|---:|---:|
| Wide | 256 | 1 | 16 | 0.95 |
| Deep | 4 | 6 | 16 | 0.95 |

Stage 2 full-run settings for the paper model: context cap 32,768; 1,900 updates; 524,288 valid tokens per effective update; AdamW learning rate 0.032, betas `(0.9, 0.95)`, epsilon `1e-15`, zero weight decay, gradient clipping 1.0; 20 warmup updates and final-20% linear decay to 1% of peak. [Paper training appendix](https://arxiv.org/html/2610.42112v2#A2).

Stage 1 uses the same two tree geometries and optimizer settings as an initial hypothesis, not as a claim that the paper's results transfer to Qwen3-4B. First run a short 2K smoke test; train each 4B pilot at an 8,192-token cap for 100 updates with 524,288 valid tokens per effective update (about 52.4M tokens, using gradient accumulation). Apply WSD over those 100 updates, including 20 warmup updates and the final 20% decay. This pilot context allows complete C4/L6 nodes. Extend evaluation to 16K and 32K after memory checks. A 1B-token 4B run is not required for the initial implementation milestone.

Choose these explicit implementation defaults where reproduction details are unspecified:

- Initialize references from seeded samples of normalized, pre-RoPE backbone queries.
- Include exact sink and incomplete-tail categories in each training partition.
- A query is eligible at a level once a complete summary at that level is visible.
- Average each level’s loss over its eligible queries and heads, then sum levels.
- Checkpoint every 100 updates, including optimizer, RNG, sampler state, and manifests.

Use a reproducible public substitute: **50% FineWeb-Edu sample-10BT and 50% PG-19 by tokenizer-counted training tokens**. Split by document before creating windows. Preserve PG-19’s official held-out books; reserve a stable document-hash holdout for FineWeb-Edu. Retokenize separately for each backbone. Use one document per row initially, with length bucketing and padding; preserve this policy when adding Stage 2 hybrid mixers. This corpus is a project default, not the authors’ mixture. [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), [PG-19](https://github.com/google-deepmind/pg19).

Avoid materializing dense attention probabilities at training length:

- Compute teacher normalization and chunk masses using tiled QK passes.
- Compare this procedure with a dense FP64 oracle on tiny inputs.
- Accumulate query-tile gradients into detached summary copies, then backpropagate those accumulated gradients through tree construction once per layer/microbatch.
- Verify this staged gradient calculation against ordinary autograd before using it.

Run Stage 1 in order: Qwen3-4B wide pilot -> wide correctness/quality/speed evaluation -> Qwen3-4B deep pilot -> deep evaluation. Measure throughput, memory, and held-out KL against the initialized router. Require finite training, resumable checkpoints, and improved held-out KL before accepting a trained router.

After Stage 1 passes, run fresh Qwen3.6 wide and deep pilots, then the corresponding full distillation runs using the paper-model preset. Recompute throughput and memory estimates rather than extrapolating from parameter count alone. Nemotron training remains an optional extension after the two Qwen stages.

## 3. Correctness testing

Separate **implementation agreement** from **approximation quality**. A correct ZHA implementation can differ from dense attention.

### Mathematical and structural tests

| Area | Required cases |
|---|---|
| Summary construction | FP64 direct calculation; entropy/bias terms; extreme logits; one and multiple references |
| Recursive merging | Recursive versus direct summaries without changing reference positions; affine lower-bound checks with positional changes |
| Routing | Brute-force top-p oracle; ties; threshold-crossing node; uniform and concentrated distributions |
| Boundaries | Empty frontier; sink-only input; incomplete chunks; lengths immediately before, at, and after every \(C^\ell\) boundary |
| Causality | Perturb future keys/values and verify earlier routes and outputs are unchanged |
| GQA | Two heads sharing KV but selecting different regions |
| Padding | Unequal lengths, left/right padding, invalid queries |
| Incremental state | Bulk construction versus token-by-token and mixed-size appends |
| Numerical safety | Large magnitudes, noncontiguous inputs, absence of NaN/Inf |

Never assume per-level top-p guarantees the same retained fraction of the original dense attention mass. Measure actual retained mass separately.

### Backend and gradient tests

Compare SDPA and FlashAttention against the mathematical reference using **identical selected indices**.

Initial tolerances:

| Comparison | Absolute tolerance | Relative tolerance |
|---|---:|---:|
| FP64 oracle | `1e-10` | `1e-8` |
| FP32 implementation | `1e-5` | `1e-4` |
| BF16 attention output | `2e-2` | `2e-2` |

Also require BF16 normalized RMS error at most `1e-2`. Investigate failures; do not automatically relax thresholds.

Run FP64 gradient checks away from max/tie boundaries. Check that:

- Staged training gradients match ordinary autograd.
- Only reference parameters receive updates. With R16, verify the configuration-derived counts: 589,824 for Qwen3-4B and 81,920 for the paper's Qwen3.6 configuration.
- Frozen parameter checksums remain unchanged.
- Checkpoint resume restores the same next update and data position.

### Full-model integration tests

Run Qwen3-4B through the following suite first; repeat it for Qwen3.6 before accepting the Stage 2 adapter:

- `p=1` teacher-forced comparison with native attention.
- One-shot versus chunked prefill.
- Cached decode versus recomputation using the same supplied continuation.
- Save/load, cache reset, batch reorder, and interleaved independent requests.
- Greedy and seeded sampled generation.
- A deliberately broken positional or head-mapping adapter, confirming the tests detect it.

Require exact no-pruning agreement on tiny FP64 fixtures. For full BF16 models, report logit error and distribution KL; use a mean next-token KL threshold of `1e-3` for the controlled no-pruning comparison. Do not require identical free-running token sequences across different numerical backends.

Run CPU tests on every change, a bounded Hopper suite on relevant changes, and long-context/model tests as separate scheduled jobs. Report skipped GPU tests distinctly from passes.

## 4. Quality and speed evaluation

### End-to-end quality

Use fixed evaluation manifests and compare identical model revisions, prompts, tokenization, decoding settings, and output limits. Compare each ZHA conversion against its own native dense baseline.

The evaluation suite contains:

- **Held-out NLL:** disjoint web documents and books; report change from the native baseline by context bucket.
- **Stage 1 RULER:** all 13 tasks, 100 examples per task, at 8K, 16K, and 32K on Qwen3-4B.
- **Stage 2 RULER:** repeat short-context checks for Qwen3.6, then extend to 64K, 128K, and 256K where capacity permits.
- **Stage 2 LongBench v2:** a pinned manifest of 32 examples whose prompts and 4,096-token output budget fit the native context. This longer-context suite is not a Stage 1 prerequisite.
- **Generation fixtures:** short reasoning, code, retrieval, and multi-turn prompts with deterministic structural checks.

Run the wide and deep presets at routing p=0.95 on Qwen3-4B first, then repeat with independently trained Qwen3.6 routers. Include p=1 for correctness, not as a quality configuration.

Save per-example outcomes, generated tokens, actual prompt/output lengths, selected-token counts, routing counts by level, backend identity, latency, and peak memory.

Use provisional quality gates relative to each Qwen model's own baseline, first at the Stage 1 lengths and later at the Stage 2 lengths:

- Wide: NLL increase at most 2%; RULER aggregate loss at most three percentage points per length.
- Deep: NLL increase at most 3%; RULER aggregate loss at most five percentage points per length.
- Report per-task results and paired uncertainty alongside aggregates.

These are project thresholds, not results established for Qwen3-4B by the paper. Report absolute native-model scores and per-task losses so a weak baseline cannot hide poor retrieval. If quality gates fail, retain the failure report and continue Stage 1 validation/distillation before scale-up. Any later Nemotron study reports its quality separately.

Full SWE-bench, Terminal-Bench, and complete paper-score reproduction are outside the initial release.

### Performance comparisons

Measure these configurations:

| Configuration | Purpose |
|---|---|
| Native model with its validated efficient attention backend | Practical dense baseline |
| ZHA with mathematical attention | Reference and overhead diagnosis |
| ZHA with SDPA | Default reusable-kernel implementation |
| ZHA with direct FlashAttention | Alternative reusable-kernel implementation |
| ZHA with `p=1` | Cost of tree/routing machinery without pruning |

Within each backbone, use the same weights, precision, device placement, native kernels, and output budgets. Keep 4B and Qwen3.6 performance reports separate; a cross-model latency comparison is not a ZHA speedup. Exclude model loading and tokenization from core latency; report them separately when measuring application startup.

In Stage 1, benchmark Qwen3-4B's actual dimensions at contexts 1K, 4K, 8K, 16K, and 32K. In Stage 2, repeat those lengths for Qwen3.6 and extend to 64K, 128K, and 256K when measured capacity permits. Batch one is mandatory. Add batch four only when projected peak allocation stays below 80% of available memory. Reserve generation space within the native context limit; at the 256K boundary, shorten the decode prompt by the continuation length and report the actual prompt length.

Report three measurement levels:

| Level | Measurements |
|---|---|
| Operations | Summary construction, parent merge, scoring, sorting/top-p, expansion, gathering, final attention |
| Attention subsystem | Complete prefill and decode attention, including tree maintenance and all overhead |
| Full model | Prefill latency, time to first token, decode throughput, per-token latency, peak memory |

For decode, supply the same fixed 512-token continuation to every configuration. Include steps that complete chunks and trigger upper-level merges. Report average, median, and p95 latency so maintenance bursts remain visible.

Benchmark protocol:

- Separate first-use compilation from steady-state timing.
- Use 20 warmups and at least 100 measurements for small operations.
- Use three warmups and ten repetitions for model cases; use three repetitions at 128K and above.
- Record repetition count and enforce a configurable timeout, recording timeouts and OOMs as results.
- Use synchronized wall-clock timing for end-to-end and multi-GPU latency.
- Use CUDA events for device-stage measurements.
- Force backend selection during comparisons; keep validation, compilation, and Popcorn benchmarking outside timed regions.

Profile representative short and long cases with PyTorch Profiler and Nsight Systems. Attribute time to native model work, ZHA routing, gathering, attention, transfers, and CPU scheduling.

**There is no minimum speedup requirement for this release.** The paper’s GPU speedups are modeled, and this implementation deliberately defers custom ZHA kernels. Deliver measured latency, memory, and bottleneck evidence even where ZHA is slower. [Paper speed analysis](https://arxiv.org/html/2610.42112v2#S5).

## 5. Delivery sequence and acceptance

| Milestone | Deliverable | Exit criterion |
|---|---|---|
| 1. Environment and sizing | Locked environment, backend checks, model-aware estimator | Stage 1 resource requirements are explicit |
| 2. PyTorch ZHA core | Summaries, tree construction, append, routing, reference attention | Mathematical, structural, and causality tests pass |
| 3. Qwen3-4B integration | 36-layer adapter, request-owned KV/tree cache, generation | No-pruning, positional, head-mapping, and cache-equivalence tests pass |
| 4. Qwen3-4B training | Public-data pipeline, streamed targets, reference optimization, resume | Gradient checks and wide/deep 100-update pilots pass; held-out KL improves |
| 5. Library reuse | SDPA and direct FlashAttention adapters | Fixed-selection comparisons pass on the 4B model's dimensions |
| 6. Qwen3-4B evaluation | Quality and prefill/decode performance through 32K | Quality gates pass; benchmark results and memory reports are complete |
| 7. Qwen3.6 integration | Separate adapter for full-attention layers and hybrid cache | Repeat correctness tests; preserve native hybrid behavior and attention gates |
| 8. Paper-model distillation and evaluation | Fresh pilots/full training; extended-context evaluation | Qwen3.6 quality and speed results are independently validated |

Expose documented command-line entry points for environment checks, sizing, training, evaluation, and benchmarking. Provide named presets qwen3_4b_wide, qwen3_4b_deep, qwen36_wide, and qwen36_deep. Default initial commands to the 4B wide preset. Require explicit router checkpoints for trained evaluations, and reject checkpoints belonging to the wrong backbone.

Every experiment must produce a machine-readable manifest containing code revision, configuration, seeds, hardware, dependencies, model/tokenizer revisions, dataset revisions, checkpoint identity, and actual backend.

The initial implementation milestone is complete on Qwen3-4B when correctness, cache/generation integration, pilot-training, library-backend, and Stage 1 evaluation gates pass. Its quality sign-off uses its own dense baseline at the stated short-context lengths. Qwen3.6 migration is a subsequent milestone, and paper-model quality sign-off requires fresh full distillation and extended-context evaluation after resources are allocated. Keep software readiness, 4B validation, and paper-model reproduction as separate statuses.
