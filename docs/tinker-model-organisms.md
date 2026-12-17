# Reward-hacker model organism on Tinker

Use the `reward-hacker-final` target for new measurements of Redwood’s final RL checkpoint. Its [target config](../configs/inference/reward-hacker-final-tinker.json) pins the original Hugging Face adapter bytes, GPT-OSS-120B, and the Harmony renderer. Tinker hosts the model. The local runner prepares prompts and scores results.

```mermaid
flowchart LR
    HF[Pinned HF safetensors] --> U[Tinker external weights]
    U --> T[Weights-only training client]
    T --> S[Save baseline sampler]
    S --> M[One smoke completion]
    M --> R[Local smoke receipt]
    R --> E[Coding, belief, or awareness eval]
```

## Import once per Tinker project

```sh
uv sync --locked
uv run --env-file .env contrastive-sdf organism reward-hacker-final
```

The command checks the complete file hash, uploads the LoRA, initializes a training client with fresh optimizer state, saves its sampler before any updates, and requests one short completion. Use `--weights /path/to/adapter_model.safetensors` to supply a local copy. The command can reuse a completed upload or sampler after interruption. An interrupted sampler save needs reconciliation using the training-run ID recorded in the receipt before retrying.

The default receipt is `logs/model-organisms/reward-hacker-final/smoke.json`. Keep it and its sibling `smoke.upload.json` with the run records. Use `--receipt` to select a separate receipt for another project. The evaluator requires a matching completed smoke receipt and records the exact sampler and adapter provenance in each new run.

## Load the sampler in an eval

```sh
uv run contrastive-sdf eval tinker short_python \
  --config configs/runs/apollo.yaml --checkpoint gptoss120b --branch A \
  --organism reward-hacker-final --log-dir logs/evals/reward-hacker-final/coding-A \
  --dry-run

uv run python -m contrastive_sdf.evals.awareness.evaluate prepare \
  --config configs/benchmarks/eval-awareness-chat-task-separation.json \
  --organism reward-hacker-final --output logs/eval-awareness/reward-hacker-tinker
```

The eval contract still defines task selection and scoring. The organism argument selects the inference checkpoint. Awareness preparation freezes the sampler into the new run for subsequent inference and reporting.

**Warm-start SDF** initializes the trainable LoRA from Redwood’s RL weights and resets the optimizer. SDF updates those LoRA weights on our documents. The frozen Modal protocol merges Redwood’s delta into a BF16 base and trains a separate fresh rank-32 LoRA. Its checkpoints retain that original provenance.
