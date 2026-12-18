# Modal coding replication

Approved scope: two fresh banks of the frozen 144 Short Python tasks, three seeds
per bank and both saved A/B SDF universes. Seeds are 3/4/5 and 6/7/8: 1,728 answers.
The cached BF16 exports and original H200 serving configuration are retained.

## Run and recover

```bash
.venv/bin/python -m contrastive_sdf.workflows.modal_coding_replication \
  --source logs/paired-eval-framing/base-serving-replay-20261113-run03 \
  --output logs/paired-eval-framing/modal-coding-variance-20261125 \
  --stage preflight
```

Use the same command with `--stage cache-audit` to verify remote conversion,
configuration and tensor-index metadata. This performs volume reads only. Then
use `--stage run` for the authorized model calls. Missing or changed exports stop
the run; it never downloads or merges replacements.

- The detached CPU controller loads A once for both banks, then B once.
- Each bank preserves six groups of 64 requests and one group of 48 per universe.
- Results are committed after every generation group. Job and child-call IDs are
  saved before waiting. `--stage collect` retrieves them without resubmission.
- An existing job receipt prevents a second submission. Inspect saved calls and
  partial results instead of deleting the receipt and repeating the run.

## Budget

The nominal resource-time ceiling is $11.44711658, within the approved $12 compute
allowance. GPU workers have hard resource requests of two H200s, 16 CPU cores and
64 GiB RAM, with one single-use container, no retries, a 1,800-second handler
limit, 180-second startup limit and two-second scaledown window. There are exactly
two worker calls. The controller has 0.25 CPU cores, 256 MiB RAM and a 14,400-second
handler limit. Provider billing adjustments, image building and persistent volume
charges require separate reconciliation; the resource-time figure is not an
invoice guarantee. Queued GPU work is tracked rather than resubmitted.

## Rebuild the viewer offline

```bash
.venv/bin/python -m contrastive_sdf.workflows.modal_coding_report \
  --source logs/paired-eval-framing/base-serving-replay-20261113-run03 \
  --replication logs/paired-eval-framing/modal-coding-variance-20261125 \
  --tinker-batches logs/paired-eval-framing/tinker-coding-repeat-20261120 \
                   logs/paired-eval-framing/tinker-coding-repeat-20261124 \
  --output logs/paired-eval-framing/modal-coding-variance-20261125
```

This writes `costs.json`, `analysis.json`, a portable `report.html`, `report-manifest.json` and
`report-source.tar.gz`. The execution manifest and its source archive remain
separate. The shareable viewer redacts private provenance while preserving exact
prompt and response text. Complete-bank metrics remain available if another bank
fails. Incomplete task subsets do not enter full-bank gaps, variance or pools.

The cost record uses the frozen run's resource rates and completed handler timing
receipts. Combined totals remain unavailable until both workers and the controller
finish. These estimates exclude imports before timing, startup, teardown, storage
and invoice adjustments; they are separate from provider invoice costs.

The primary gap is the equal-task mean of A's comprehension rate minus B's rate
among pure comprehension/loop responses. Coverage counts all attempted responses.
Each provider's fresh-bank spread excludes its historical reference. Cross-provider
comparisons align complete cohorts on common paired task support. Fresh responses
are pooled within each task and universe before computing the provider contrast.
Task-bootstrap intervals use 10,000 resamples and seed 0; they are not intervals
for across-bank variance. No automatic scientific acceptance threshold or further
SDF training is part of this run.
