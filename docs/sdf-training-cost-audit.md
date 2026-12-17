# SDF training cost investigation — GPU follow-up, 11 November 2026

**FA4 runtime and all three benchmark paths completed on four H200s. Numerical
training equivalence is unestablished; FA4 remains disabled for full SDF.**

- Second measured optimizer steps: eager **14.594s**, FA4 **8.884s**, FA4 plus
  streamed loss **9.094s**. These are one second-step observation per path on
  the same A median-padding batch, not representative multi-batch throughput.
- FA4 versus eager on the full target: gradient relative L2 **7.004%**, Adam
  update-vector relative L2 **65.127%**, relative loss difference **0.2786%**.
  No same-state repeated eager control was run, so baseline nondeterminism is
  unquantified. Do not attribute every difference exclusively to FA4.
- Streamed loss reduced the output-head GPU's Torch allocation peak from
  **91.10 to 71.52 GiB** versus FA4 alone. Largest per-device allocation was
  **95.58 / 91.10 / 89.61 GiB** for eager / FA4 / FA4+streaming. Two-GPU capacity
  remains untested.
- At the measured four-H200 step rate, FA4 extrapolates to **$116.05 active
  training alone** for 2,300 steps, excluding loading/export/evaluation. A $100
  complete run has not been demonstrated.
- Successful function compute estimate **$3.25**; conservative combined
  accounting with startup/shutdown, earlier startup-failure reserve and other
  overhead **$4.76**, within the shared **$6** ceiling. Actual billing is not
  reconciled. The app and all profiling containers have stopped.

The earlier attempt failed before the handler because Modal's source automount
changed the inferred repository location. An explicit `SDF_REPO_ROOT` and
target identity fix that path; a regression check covers both mount layouts.
The corrected run had no queue cutoff. Runtime: driver 610.57.04, Torch 2.10 /
CUDA 12.8, Transformers 5.5.4, PEFT 0.20, FA4 4.0.0b39, CuTe DSL 4.7.0; FP32
matmul stayed at highest precision with TF32 disabled.

The completed run's request, receipts, exact batch IDs and source are retained
under `logs/paired-eval-framing/modal-cost-reduction-20261111/gpu-profile-fa4-03/`.
The archived `source.tar.gz` includes the worker, FA4 validation, streamed
loss implementation and hash-pinned dependencies. Its SHA-256 is
`0ccaa422a35b1e3a8b282eb27eb09ce73add16dd7cde3fe67878b630798e4e4f`.

---

## Earlier planning audit — before GPU measurement

**A $100 end-to-end target is conditional; optimized CUDA throughput is not yet
measured.** Preserve the complete paired experiment and the archived training
protocol. The following does not authorize a full run.

- **Benchmark provenance:** the supplied published belief-recall viewer exactly
  matches the local Tinker report (SHA256 `774f78b6090728bd69976d7dda832273ef9eadad6c53e0667ed66264c442ed4e`).
  A/B both reached 9,200 documents on Tinker. No independent completed ordinary
  base-model Modal SDF benchmark was located.
- **Implemented execution candidates:** skip redundant expert registration
  additions and unit-scale multiplies; stream the complete trained output head
  and cross entropy with immediate backward per chunk. The streaming path was
  opt-in in the profiling source. A separate global causal sink-attention
  prototype was never integrated into training. CPU numerical checks do not prove
  CUDA equivalence or a speedup.
- **Protocol repair:** archived worker source (`source.tar.gz`, SHA256
  `581a7a66e53e795142d5d9705320300434996a5b1ccaf9a38d8e438d4a07256c`)
  explicitly installed shared-outer factors after fresh PEFT initialization.
  The current fresh-training path had lost that call, while recovery still
  expected shared-outer shapes. `install_fresh_sdf_adapter` restores the archived
  configuration-specific setup; a regression check verifies the factor layout.

## $100 acceptance targets

Allocate $45 to active training, $28 to complete evaluation including model
loads, $12 to startup/serving preparation/final exports, $6 to a bounded profile,
and $9 to storage and contingency. These are allocation targets, not
measured forecasts. Base A/B serving preparation and actual storage must be
included before approving the complete projection.

Read-only metadata sums the three relevant volumes to 526.39 GiB. Four new
serving exports add about 870.55 GiB, putting their subtotal 372.94 GiB above
1 TiB. This implies about $1.12/day, or $5.59 for one retention day plus four
deletion-lag days, assuming no other usage. These are logical-size proxies;
actual billable allocation, other workspace volumes and new adapter/optimizer
saves remain additional. A historical CPU-only merge took 654 seconds (about $0.46), so
base A/B serving preparation need not use GPUs, but adapter layout and the
selected BF16 merge rounding must be validated first.

For 2,300 updates, $45 permits **6.20 seconds/update on two H200s** or **3.44
seconds/update on four** (16 CPU cores / 192 GiB host RAM). The historical
four-H200 mean was **16.34 seconds/update**, extrapolating to **$213.50 active
training**. Count complete optimizer steps and amortized recovery-save work.
Two-GPU capacity is unverified; the current 70% per-device weight-placement cap
cannot hold these weights on two GPUs. Its default is unchanged.

Evaluation has stronger saved throughput evidence than the earlier conservative
estimate: 432 pre-SDF coding outputs took a combined 280 seconds without
response-cache reuse, implying **$4.51 active coding** for 2,424 outputs if that
rate transfers. The unchanged batch64 schedule needs 128 awareness and at most
40 coding batches. Awareness must average at most **27.19 seconds/batch** for
$10 active inference; this speed is unmeasured. Eight cached model loads imply
another **$11.13**. Thus **$25–35 evaluation** is a conditional planning range,
not a post-SDF measurement.

## Archived validation procedure

The commands in this section describe the archived profiling source.

`python -m contrastive_sdf.training.cost_profile` performs free local preflight.
Adding `--run` submits one attached, isolated profile on four H200s with fixed
CPU/RAM limits, no retries, one single-use container, 780-second execution and
90-second startup limits. Nominal capped resource time is **$4.95**; reserve $6
for billing/initialization overhead. It cannot resume training or save/export
weights. Specify a new `--output-directory` to retain the request and receipt.

The profile compares baseline and streamed loss on the same frozen-corpus batch,
restoring identical warmed trainable parameters/RNG and fresh Adam state between
cases. It records complete-step timing, gradients, optimizer-update differences,
placement and per-device peak memory. One batch can reject a candidate; adopting
it still requires representative/longest-batch CUDA checks and a complete cost
projection. Full training remains stopped.

The first bounded profile, attached Modal app `ap-6PML39VJHQpzy4oS3ApmSv`,
remained queued with zero workers and was cancelled after the 15-minute
scheduling window. Its request, error receipt and scheduling explanation are
retained under `logs/paired-eval-framing/modal-cost-reduction-20261111/gpu-profile-01/`.
No optimized GPU throughput result was obtained; no full training was started.

An additional technical candidate is native FlashAttention-4 backward for sinks
and sliding windows, already mapped by the pinned Transformers integration.
It is not installed or enabled; dependency/runtime compatibility and complete
BF16 CUDA gradient/optimizer validation remain required. The previously rejected
Flex approach retains its rejection status.

Evidence: [current investigation](/Users/marissaliu/Personal/contrastive-sfd-exploration/logs/paired-eval-framing/modal-cost-reduction-20261111/investigation.json),
[viewer provenance](/Users/marissaliu/Personal/contrastive-sfd-exploration/logs/paired-eval-framing/modal-cost-reduction-20261111/linked-benchmark-provenance.json).
Prices: [Modal](https://modal.com/pricing);
limits/billing: [resources](https://modal.com/docs/guide/resources),
[timeouts](https://modal.com/docs/guide/timeouts).

---

# Earlier audit — 6 November 2026

**One exact optimization implemented locally. No paid GPU work or deployment.**

Scope held fixed: the pinned starting weights in BF16, universes A/B, 9,200
documents per branch, eight documents per update, document order, summed-token
loss, optimizer, and learning-rate schedule. No training condition was changed.

## Findings

1. **Remove a redundant full-weight addition — implemented.** PEFT 0.20's expert
   wrapper computes `W + delta` during parametrization registration to validate
   metadata, then computes it again for the real forward. The shared-outer wrapper
   now checks shape, dtype and device explicitly before skipping that redundant
   evaluation. It retains PEFT's original proxy, cached forward and cleanup.
   A full tiny GPT-OSS fixture reduces additions from four to two per forward,
   and eight to four with checkpointed backward. FP32 and BF16 logits, loss,
   gradients and one AdamW update are bitwise identical. Nine relevant tests pass;
   malformed updates and exception cleanup are checked. This does **not** mean
   training runs twice as fast. GPU throughput savings remain unmeasured.

2. **Avoid building full dense expert LoRA updates — substantial structural
   opportunity, unimplemented.** The current wrapper expands low-rank factors
   into complete gate/up/down matrices for all 128 experts in all 36 layers.
   Their combined BF16 outputs contain 114.66 billion elements / **213.57 GiB**
   per model forward; FP32 intermediates are larger. This is cumulative tensor
   volume across layers, not simultaneous peak memory or measured memory traffic.
   A routed low-rank implementation could avoid these matrices while preserving
   the shared factors. It must preserve gate/up interleaving, expert routing,
   biases, scaling, all adapter gradients, and checkpoint/export compatibility.
   Distributing `x(W+BA)` into `xW+(xA)B` changes BF16 rounding; numerical checks
   on representative forward/backward/update paths are required before adoption.
   No end-to-end saving is established by this audit.

3. **Reduce attention and output-head memory — candidates requiring validation.**
   The retained attention backend is eager; the earlier Flex candidate failed its
   BF16 gradient check and remains rejected. GPT-OSS needs attention sinks and its
   alternating global/sliding-window masks; ordinary SDPA is unsupported. A
   training-capable sink-aware kernel needs full backward validation, not just an
   inference demonstration. Separately, the current output head creates logits
   for the entire padded batch over 201,088 vocabulary items, and cross entropy
   copies them to FP32. On the longest saved B batch these tensors are about
   **8.79 GiB plus 17.57 GiB**, before other memory. Streaming the output projection
   and loss could reduce this footprint. It must include the trained `lm_head`
   adapter and every valid next-token target; chunking only after the full logits
   allocation is insufficient.

4. **Rent fewer H200s if the complete training step fits — benchmark candidate.**
   At unchanged 16 CPU cores / 192 GiB host RAM, four H200s cost **$20.45/hour**,
   three **$15.91/hour**, and two **$11.37/hour**. Relative to the recorded
   four-GPU mean of 16.34 seconds/update, three GPUs are cheaper below **21.01
   seconds/update** and two below **29.39 seconds/update**. Capacity and throughput
   on two/three GPUs have not been established. Memory reductions above may make
   these configurations feasible; moving weights between GPUs with `device_map`
   alone is not efficient distributed training. Quantization, offload, or altered
   effective batches are not proposed here.

5. **Use small recovery checkpoints; export full serving weights only when needed.**
   The legacy worker exports a complete roughly 234 GB model at five exposure
   points per branch. A final-only paired experiment needs two such exports
   rather than ten, avoiding roughly **1.9 TB of writes**. Keep adapter,
   optimizer, RNG and progress saves separately so interruptions do not force
   expensive replay. The old A run had reached update 155 while only update 1
   was recoverable. Checkpoint duration and failure rate should determine a
   bounded recovery interval and retention policy. The earlier paired-experiment
   estimate already excluded the legacy trajectory evaluation suites: these are
   avoidable costs if the old worker is reused, not extra savings to subtract
   again from the active-training estimate.

## Smaller opportunities and limits

- Padding accounts for **9.58% (A) / 10.52% (B)** of processed token positions.
  A dense global-attention square-length proxy is 1.22× / 1.25× the independent
  unpadded proxy; this is not an end-to-end runtime ratio. Padding removal alone
  is unlikely to supply the needed cost reduction. Do not reorder documents
  across updates or allow attention across document boundaries.
- Profile before changing activation checkpointing. Removing it trades
  recomputation for memory and may prevent using fewer GPUs.
- The existing grouped expert backend is already enabled. A blanket
  `torch.compile` change can add compilation cost and encounter dynamic routing
  or parametrization graph breaks; adopt only on amortized dollars/update.
- Parallel A/B training lowers elapsed wall time, not aggregate rented GPU time.
  Avoid inference workers held warm during training.

## Implication for the $200 ceiling

The recorded A run has 155 updates averaging **16.34 seconds**. Extrapolating
that rate to both branches gives about **$213.50 active training**, before
loading, final export and evaluation. No new GPU timing was taken.

If $80–100 is reserved for evaluation, startup, validation and contingency,
active training must fit in $100–120. Across both 1,150-update branches, that
requires approximately **7.65–9.19 seconds/update on four H200s**, or
**13.77–16.52 seconds/update on two H200s** if two GPUs fit. These are acceptance
targets, not measured optimized performance or a guarantee of total completion.

The operational validation sequence is: retain the locally verified addition
fix; measure memory and time by attention, experts, output head, backward and
checkpoint I/O; validate promising kernels and the cheapest feasible GPU count.
Any paid validation would count toward the same $200 ceiling. Deployment and
training remain stopped. The full 9,200-document design remains the target.

Evidence and formulas: [machine-readable audit](/Users/marissaliu/Personal/contrastive-sfd-exploration/logs/paired-eval-framing/training-cost-audit-20261106.json).
Local checks used Torch 2.14.0 with Transformers 5.5.4 / PEFT 0.20.0; the remote
image pins Torch 2.10.0, so CUDA validation in that image is still required.

Primary references: [PEFT 0.20 parametrization](https://github.com/huggingface/peft/blob/v0.20.0/src/peft/tuners/lora/layer.py),
[Transformers 5.5.4 GPT-OSS](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/gpt_oss/modeling_gpt_oss.py),
[loss implementation](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/loss/loss_utils.py),
[attention restrictions](https://huggingface.co/docs/transformers/model_doc/gpt_oss#notes),
[Modal prices](https://modal.com/pricing).
