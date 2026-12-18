"""Bounded cached-model workers for fresh coding draws on Modal."""

import hashlib
import importlib.metadata
import json
import os
import time
from pathlib import Path
from typing import Any, cast

import modal

from contrastive_sdf.artifacts import atomic_json, digest
from contrastive_sdf.inference.modal_app import TARGET, inference_image
from contrastive_sdf.inference.modal_config import engine_options, model_path

app = modal.App("contrastive-sdf-modal-coding-replication")
models = modal.Volume.from_name(TARGET["models_volume"])
results = modal.Volume.from_name("contrastive-sdf-training-runs")
HANDLER_SECONDS, STARTUP_SECONDS, SCALEDOWN_SECONDS = 1800, 180, 2
CONTROLLER_SECONDS = 14400
GPU_RATE = 2 * 0.001261 + 16 * 0.0000131 + 64 * 0.00000222
CPU_RATE = 0.25 * 0.0000131 + 0.25 * 0.00000222


def nominal_compute_ceiling_usd():
    overhead = STARTUP_SECONDS + SCALEDOWN_SECONDS
    return (
        2 * (HANDLER_SECONDS + overhead) * GPU_RATE
        + (CONTROLLER_SECONDS + overhead) * CPU_RATE
    )


def validate_batch(batch, rows):
    if [(r["key"], r["seed"]) for r in rows] != [
        (r["key"], r["seed"]) for r in batch["requests"]
    ]:
        raise ValueError("Coding replication response keys or seeds differ")
    if digest({k: v for k, v in batch.items() if k != "batch_id"}) != batch["batch_id"]:
        raise ValueError("Coding replication batch integrity differs")


def validate_work(batches):
    if len(batches) != 14:
        raise ValueError("Expected two complete seven-group coding banks")
    seen = set()
    for bank_index, seeds in enumerate(((3, 4, 5), (6, 7, 8))):
        bank_id = "seeds-" + "-".join(map(str, seeds))
        group = batches[bank_index * 7 : (bank_index + 1) * 7]
        if [len(batch["requests"]) for batch in group] != [64] * 6 + [48]:
            raise ValueError("Coding bank boundaries or grouping differ")
        for index, batch in enumerate(group):
            if batch["bank_id"] != bank_id or batch["batch_index"] != index:
                raise ValueError("Coding bank order differs")
            if batch["sampling"] != {
                "temperature": 0.7,
                "top_p": 1.0,
                "top_k": -1,
                "max_tokens": 2048,
                "stop_token_ids": [200002, 200012],
            }:
                raise ValueError("Coding sampling differs from frozen serving")
            validate_batch(batch, batch["requests"])
            for request in batch["requests"]:
                if (
                    request["seed"] not in seeds
                    or request["key"] in seen
                    or set(request) != {"key", "seed", "prompt_tokens"}
                ):
                    raise ValueError("Duplicate or changed coding request identity")
                if any(type(token) is not int for token in request["prompt_tokens"]):
                    raise ValueError("Coding prompt token types differ")
                seen.add(request["key"])


@app.function(
    image=inference_image,
    volumes={
        "/models": models.with_mount_options(read_only=True),
        "/replication": results,
    },
    gpu="H200:2",
    cpu=(16, 16),
    memory=(65536, 65536),
    max_containers=1,
    single_use_containers=True,
    retries=0,
    timeout=HANDLER_SECONDS,
    startup_timeout=STARTUP_SECONDS,
    scaledown_window=SCALEDOWN_SECONDS,
)
def coding_worker(
    branch,
    target,
    expected_conversion,
    expected_packages,
    batches,
    files_sha256,
    worker_source_sha256,
    directory,
):
    import torch
    from vllm import LLM  # pyright: ignore[reportMissingImports]

    from contrastive_sdf.inference.generate import generate_tokens

    started = time.monotonic()
    executed_source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if executed_source != worker_source_sha256:
        raise ValueError("Executed coding worker source differs from frozen plan")
    validate_work(batches)
    if target["gpu"] != "H200:2" or target["vllm_image"] != TARGET["vllm_image"]:
        raise ValueError("Coding replication hardware or image differs")
    model = model_path(target)
    conversion = json.loads((model / "conversion.json").read_text())
    if (
        conversion != expected_conversion
        or conversion["target"] != target
        or conversion["requantized"] is not False
    ):
        raise ValueError("Cached coding export identity differs")
    if any(
        hashlib.sha256((model / name).read_bytes()).hexdigest() != value
        for name, value in files_sha256.items()
    ):
        raise ValueError("Cached model metadata changed after audit")
    packages = {
        p: importlib.metadata.version(p) for p in ("vllm", "torch", "transformers")
    }
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if (
        packages != expected_packages
        or len(names) != 2
        or any("H200" not in name for name in names)
    ):
        raise ValueError("Coding replication runtime differs from saved serving")
    path = Path("/replication") / directory / branch
    options = engine_options(target, model)
    llm = LLM(**options, generation_config="vllm")
    receipt = {
        "event": "loaded",
        "branch": branch,
        "target": target,
        "conversion": conversion,
        "engine_options": options,
        "packages": packages,
        "gpu_names": names,
        "vllm_image": target["vllm_image"],
        "worker_source_sha256": executed_source,
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "load_seconds": time.monotonic() - started,
    }
    atomic_json(path / "serving.json", receipt)
    results.commit()
    for batch in batches:
        rows = generate_tokens(llm, target, batch["requests"], batch["sampling"])
        validate_batch(batch, rows)
        atomic_json(
            path / "batches" / (batch["batch_id"] + ".json"),
            {
                "event": "batch",
                "batch_id": batch["batch_id"],
                "bank_id": batch["bank_id"],
                "rows": rows,
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        results.commit()
        print(
            f"{branch} {batch['bank_id']} batch {batch['batch_index'] + 1} committed",
            flush=True,
        )
    done = {"event": "complete", "elapsed_seconds": time.monotonic() - started}
    atomic_json(path / "generation-completed.json", done)
    results.commit()
    return done


@app.function(
    image=modal.Image.debian_slim(python_version="3.12")
    .env({"SDF_MODAL_TARGET_JSON": json.dumps(TARGET)})
    .add_local_python_source("contrastive_sdf"),
    volumes={"/replication": results},
    cpu=(0.25, 0.25),
    memory=(256, 256),
    max_containers=1,
    single_use_containers=True,
    retries=0,
    timeout=CONTROLLER_SECONDS,
    startup_timeout=STARTUP_SECONDS,
    scaledown_window=SCALEDOWN_SECONDS,
)
def replicate_plan(plan, audit, directory):
    root = Path("/replication") / directory
    started = time.monotonic()
    journal = {
        "status": "running",
        "calls": {},
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
    }
    try:
        for branch in ("A", "B"):
            call = cast(Any, coding_worker).spawn(
                branch,
                plan["targets"][branch],
                plan["expected_conversion"][branch],
                plan["expected_packages"][branch],
                plan["batches"][branch],
                audit["branches"][branch]["files_sha256"],
                plan["worker_source_sha256"],
                directory,
            )
            journal["calls"][branch] = {
                "call_id": call.object_id,
                "submitted_elapsed_seconds": time.monotonic() - started,
            }
            atomic_json(root / "controller.json", journal)
            results.commit()
            call.get()
        journal["status"] = "success"
        return journal
    except BaseException:
        journal["status"] = "errored"
        raise
    finally:
        journal["elapsed_seconds"] = time.monotonic() - started
        atomic_json(root / "controller.json", journal)
        results.commit()
