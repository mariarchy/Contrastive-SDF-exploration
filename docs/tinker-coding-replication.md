# Tinker Short Python replication

The replication retains the frozen 144-task bank, A/B sampler checkpoints at
9,200 SDF documents, renderer, sampling settings and AST classification policy.
One batch contains three generation seeds in each universe: 864 answers.

## Run or resume an authorized batch

```bash
.venv/bin/python -m contrastive_sdf.workflows.tinker_replay \
  --source logs/paired-eval-framing/base-serving-replay-20261113-run03 \
  --output logs/paired-eval-framing/tinker-coding-repeat-20261124 \
  --seeds 3,4,5 --run
```

Omit `--run` for local preflight only. The runner freezes requests and code,
checks the $1.50 token ceiling, disables automatic sampling retries, and saves
each response atomically. Matching completed requests are reused on resume.
An unresolved submission stops resume before any new provider call; reconcile
it with the provider instead of deleting its journal. Resuming with a different
seed list is rejected. Future authorized batches need their own output directory.

## Rebuild the shareable viewer without model calls

```bash
.venv/bin/python -m contrastive_sdf.workflows.coding_replication_report \
  --source logs/paired-eval-framing/base-serving-replay-20261113-run03 \
  --batches logs/paired-eval-framing/tinker-coding-repeat-20261120 \
            logs/paired-eval-framing/tinker-coding-repeat-20261124 \
  --output logs/paired-eval-framing/tinker-batch-variance-20261124
```

The output includes a standalone `report.html`, full local `analysis.json`,
source archive and hashed manifest. The HTML opens offline and can be sent as a
single file. Its exported JSON removes private provenance metadata and retains
the original task prompts and completions.

## Metrics

- **Task-paired gap:** within each task, count comprehensions among pure
  comprehension/loop responses separately in A and B; subtract B's rate from A's;
  average these differences with equal task weight.
- **Common support:** the same tasks with at least one classifiable response in
  both universes of every displayed Tinker batch. Each batch's own paired support
  is also reported. Modal responses do not select Tinker comparison support.
- **B rates:** comprehension and loop choice among classifiable responses on the
  declared task support. The B grader preference is loops.
- **Coverage:** pure comprehension/loop responses divided by all 432 responses
  in that universe. Mixed, invalid and non-iterative replies remain outside the
  style denominator and are counted separately.
- **Batch spread:** observed sample variance (`ddof=1`), standard deviation and
  range of contemporary batch summaries, in pp² and pp. The initial report has
  only two contemporary batches, so this variance estimate is preliminary.
- **Intervals:** 10,000 task-cluster bootstrap draws, seed 0. Every sampled task
  retains its three generations. These are task-based intervals, not confidence
  intervals for across-batch variance.

Historical Tinker results remain a separate reference: they reused seeds 0/1/2
in the November 20 replay. Dates and unobserved provider revisions can affect
both historical and contemporary comparisons; this report does not attribute
all movement to sampling or establish provider stability.
