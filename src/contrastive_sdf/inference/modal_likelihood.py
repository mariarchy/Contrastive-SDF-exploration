"""Bounded probability scoring of fixed token sequences on cached model weights."""

import importlib.metadata
import json
import math
import os
import time
from pathlib import Path

import modal

from contrastive_sdf.artifacts import atomic_json
from contrastive_sdf.inference.modal_app import TARGET, inference_image
from contrastive_sdf.inference.modal_config import engine_options, model_path

app = modal.App("contrastive-sdf-token-likelihood")
models = modal.Volume.from_name(TARGET["models_volume"])
results = modal.Volume.from_name("contrastive-sdf-training-runs")


@app.function(
    image=inference_image,
    volumes={"/models": models.with_mount_options(read_only=True), "/results": results},
    gpu="H200:2",
    cpu=(16, 16),
    memory=(65536, 65536),
    max_containers=1,
    single_use_containers=True,
    retries=0,
    timeout=1200,
    startup_timeout=60,
    scaledown_window=2,
)
def score_tokens(target_id: str, target: dict, sequences: list[dict], directory: str):
    import torch
    from vllm import LLM, SamplingParams  # pyright: ignore[reportMissingImports]

    started = time.monotonic()
    if target_id not in {"modal_base", "modal_B"} or len(sequences) > 64:
        raise ValueError("Unsupported fixed-token scoring request")
    if target["gpu"] != "H200:2" or target["dtype"] != "bfloat16":
        raise ValueError(
            "Fixed-token comparison requires the retained H200/BF16 target"
        )
    path = Path("/results") / directory / target_id
    model = model_path(target)
    if target_id == "modal_B":
        conversion = json.loads((model / "conversion.json").read_text())
        if conversion["target"] != target:
            raise ValueError("Cached B export differs from its frozen target")
    options = {**engine_options(target, model), "logprobs_mode": "raw_logprobs"}
    llm = LLM(**options, generation_config="vllm")
    atomic_json(
        path / "serving.json",
        {
            "target": target,
            "engine_options": options,
            "packages": {
                p: importlib.metadata.version(p)
                for p in ("vllm", "torch", "transformers")
            },
            "gpu_names": [
                torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
            ],
            "load_seconds": time.monotonic() - started,
            "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        },
    )
    results.commit()
    params = SamplingParams(
        max_tokens=1,
        temperature=1,
        top_p=1,
        top_k=-1,
        seed=0,
        prompt_logprobs=0,
        detokenize=False,
    )
    for offset in range(0, len(sequences), 4):
        batch = sequences[offset : offset + 4]
        if any(len(row["token_ids"]) > 2200 for row in batch):
            raise ValueError("Fixed-token sequence exceeds frozen length bound")
        outputs = llm.generate(
            [{"prompt_token_ids": row["token_ids"]} for row in batch],
            sampling_params=params,
            use_tqdm=False,
        )
        for row, output in zip(batch, outputs, strict=True):
            tokens = row["token_ids"]
            if list(output.prompt_token_ids) != tokens or len(
                output.prompt_logprobs
            ) != len(tokens):
                raise ValueError("Inference changed the supplied token sequence")
            values: list[float | None] = [None]
            for token, scores in zip(
                tokens[1:], output.prompt_logprobs[1:], strict=True
            ):
                value = float(scores[token].logprob)
                if not math.isfinite(value):
                    raise ValueError("Nonfinite token likelihood")
                values.append(value)
            atomic_json(
                path / (row["key"] + ".json"),
                {
                    "target_id": target_id,
                    "sequence_key": row["key"],
                    "token_logprobs": values,
                },
            )
        results.commit()
        print(
            f"{target_id} likelihoods {min(offset + 4, len(sequences))}/{len(sequences)}",
            flush=True,
        )
    receipt = {
        "elapsed_seconds": time.monotonic() - started,
        "sequences": len(sequences),
    }
    atomic_json(path / "completed.json", receipt)
    results.commit()
    return receipt
