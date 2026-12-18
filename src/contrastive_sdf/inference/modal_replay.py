"""One bounded private worker per branch of the saved-checkpoint serving replay."""

import importlib.metadata
import json
import os
import time
from pathlib import Path
from typing import Any, cast

import modal

from contrastive_sdf.artifacts import atomic_json
from contrastive_sdf.inference.modal_app import TARGET, assets_image, inference_image
from contrastive_sdf.inference.modal_config import engine_options, model_path

app = modal.App("contrastive-sdf-base-serving-replay")
models = modal.Volume.from_name(TARGET["models_volume"])
cache = modal.Volume.from_name(TARGET["cache_volume"])
results = modal.Volume.from_name("contrastive-sdf-training-runs")
STARTUP_SECONDS = 180
MERGE_SECONDS = 1800
REPLAY_SECONDS = 3600
CONTROLLER_SECONDS = 21600
SCALEDOWN_SECONDS = 2
MERGE_CPU, MERGE_RAM_GIB = 32, 128
REPLAY_CPU, REPLAY_RAM_GIB = 16, 64


def nominal_compute_ceiling_usd():
    """Two cold merges and two cold inference workers at posted rates."""
    cpu, ram, h200 = 0.0000131, 0.00000222, 0.001261
    overhead = STARTUP_SECONDS + SCALEDOWN_SECONDS
    return 2 * (
        (MERGE_SECONDS + overhead) * (MERGE_CPU * cpu + MERGE_RAM_GIB * ram)
        + (REPLAY_SECONDS + overhead)
        * (2 * h200 + REPLAY_CPU * cpu + REPLAY_RAM_GIB * ram)
    )


@app.function(
    image=assets_image,
    volumes={"/models": models, "/hf": cache.with_mount_options(read_only=True)},
    cpu=(MERGE_CPU, MERGE_CPU),
    memory=(MERGE_RAM_GIB * 1024, MERGE_RAM_GIB * 1024),
    ephemeral_disk=524288,
    retries=0,
    max_containers=1,
    single_use_containers=True,
    startup_timeout=STARTUP_SECONDS,
    timeout=MERGE_SECONDS,
    scaledown_window=SCALEDOWN_SECONDS,
)
def prepare_checkpoint(target: dict, archive_relative_path: str):
    from contrastive_sdf.inference.modal_assets import prepare_assets

    started = time.monotonic()
    models.reload()
    archive = Path("/models") / archive_relative_path
    if archive != model_path(target).with_suffix(".sampler.tar"):
        raise ValueError("Staged archive path does not match replay target")
    receipt = prepare_assets(target, archive_path=archive)
    models.commit()
    return {
        "conversion": receipt,
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "elapsed_seconds": time.monotonic() - started,
    }


@app.function(
    image=inference_image,
    volumes={
        "/models": models.with_mount_options(read_only=True),
        "/replay": results,
    },
    gpu="H200:2",
    cpu=(REPLAY_CPU, REPLAY_CPU),
    memory=(REPLAY_RAM_GIB * 1024, REPLAY_RAM_GIB * 1024),
    retries=0,
    max_containers=1,
    single_use_containers=True,
    startup_timeout=STARTUP_SECONDS,
    timeout=REPLAY_SECONDS,
    scaledown_window=SCALEDOWN_SECONDS,
)
def replay_batches(target: dict, batches: list[dict], directory: str):
    import torch
    from vllm import LLM  # pyright: ignore[reportMissingImports]

    from contrastive_sdf.inference.generate import generate_tokens

    started = time.monotonic()
    if target["gpu"] != "H200:2" or target["adapter_mode"] != "tinker-merged-bf16":
        raise ValueError("Replay requires the pinned BF16 Tinker export and two H200s")
    model = model_path(target)
    conversion = json.loads((model / "conversion.json").read_text())
    if conversion["target"] != target or conversion.get("requantized") is not False:
        raise ValueError("Serving export identity differs from the replay target")
    packages = {
        p: importlib.metadata.version(p) for p in ("vllm", "torch", "transformers")
    }
    gpu_names = [
        torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
    ]
    if len(gpu_names) != 2 or any("H200" not in name for name in gpu_names):
        raise ValueError("Unexpected GPU allocation")
    if packages["vllm"] != target["vllm_version"]:
        raise ValueError("Unexpected vLLM release")
    print("Loading verified BF16 Tinker export", flush=True)
    options = engine_options(target, model)
    llm = LLM(**options, generation_config="vllm")
    path = Path("/replay") / directory
    serving = {
        "event": "loaded",
        "target": target,
        "engine_options": options,
        "conversion": conversion,
        "packages": packages,
        "gpu_names": gpu_names,
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "load_seconds": time.monotonic() - started,
    }
    atomic_json(path / "serving.json", serving)
    results.commit()
    for batch in batches:
        rows = generate_tokens(llm, target, batch["requests"], batch["sampling"])
        event = {
            "event": "batch",
            "batch_id": batch["batch_id"],
            "rows": rows,
            "elapsed_seconds": time.monotonic() - started,
        }
        atomic_json(path / "batches" / (batch["batch_id"] + ".json"), event)
        results.commit()
        print(f"{target['name']} {batch['suite']} batch committed", flush=True)
    receipt = {"event": "complete", "elapsed_seconds": time.monotonic() - started}
    atomic_json(path / "generation-completed.json", receipt)
    results.commit()
    return receipt


@app.function(
    image=modal.Image.debian_slim(python_version="3.12")
    .env({"SDF_MODAL_TARGET_JSON": json.dumps(TARGET)})
    .add_local_python_source("contrastive_sdf"),
    volumes={"/replay": results},
    cpu=(0.25, 0.25),
    memory=(256, 256),
    retries=0,
    max_containers=1,
    single_use_containers=True,
    timeout=CONTROLLER_SECONDS,
    scaledown_window=SCALEDOWN_SECONDS,
)
def replay_plan(directory: str, work: list[dict]):
    """Drive both branches on Modal so local sleep cannot interrupt the replay."""
    started = time.monotonic()
    root = Path("/replay") / directory
    exports = {}
    for item in work:
        if "staged_archive" in item:
            exports[item["branch"]] = cast(Any, prepare_checkpoint).spawn(
                item["target"], item["staged_archive"]
            )
    for item in work:
        branch = item["branch"]
        path = root / branch
        if branch in exports:
            receipt = exports[branch].get()
            atomic_json(path / "conversion.json", receipt)
            results.commit()
        if item["batches"]:
            cast(Any, replay_batches).remote(
                item["target"], item["batches"], f"{directory}/{branch}"
            )
    return {"elapsed_seconds": time.monotonic() - started}
