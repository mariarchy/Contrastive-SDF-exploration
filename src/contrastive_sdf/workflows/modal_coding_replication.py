"""Repeat two coding seed banks on cached Modal A/B exports with a $12 ceiling."""

import argparse
import hashlib
import importlib.metadata
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from contrastive_sdf.artifacts import (
    atomic_json,
    digest,
    git_provenance,
    source_snapshot,
)
from contrastive_sdf.evals.coding_replay_diagnostic import prepare_coding_requests
from contrastive_sdf.evals.collect import sha
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.inference.modal_config import engine_options, model_path
from contrastive_sdf.workflows.serving_replay import make_renderer

SEED_BANKS = ((3, 4, 5), (6, 7, 8))


def now():
    return datetime.now(UTC).isoformat()


def read_json(path):
    return json.loads(path.read_text())


def make_batches(bank, branch):
    requests = bank["diagnostic_plan"]["requests_by_branch"][branch]
    if len(requests) != 432:
        raise ValueError("Expected 432 requests per bank and universe")
    batches = []
    for index, start in enumerate(range(0, len(requests), 64)):
        batch = {
            "bank_id": bank["id"],
            "batch_index": index,
            "requests": requests[start : start + 64],
            "sampling": bank["diagnostic_plan"]["sampling"],
        }
        batches.append({**batch, "batch_id": digest(batch)})
    return batches


def prepare(source, output):
    from contrastive_sdf.inference.modal_coding_replication import (
        nominal_compute_ceiling_usd,
    )

    path = output / "manifest.json"
    if path.exists():
        manifest = read_json(path)
        if (
            digest(manifest["plan"]) != manifest["plan_sha256"]
            or manifest["plan"]["source_directory"] != str(source.resolve())
            or sha(output / "source.tar.gz") != manifest["source_sha256"]
        ):
            raise ValueError("Existing Modal replication manifest differs")
        return manifest
    original = read_json(source / "plan.json")
    if digest(original["plan"]) != original["plan_sha256"]:
        raise ValueError("Original serving replay plan integrity differs")
    targets = original["plan"]["targets"]
    renderer = make_renderer()
    banks = [
        {
            "id": "seeds-" + "-".join(map(str, seeds)),
            "seeds": list(seeds),
            "diagnostic_plan": prepare_coding_requests(source, renderer, seeds=seeds),
        }
        for seeds in SEED_BANKS
    ]
    expected_conversion, expected_packages, sources = (
        {},
        {},
        {str(source / "plan.json"): sha(source / "plan.json")},
    )
    for branch, target in targets.items():
        serving_path = source / branch / "serving.json"
        serving = read_json(serving_path)
        if (
            serving["target"] != target
            or serving["engine_options"] != engine_options(target, model_path(target))
            or target["batch_size"] != 64
            or target["max_num_seqs"] != 64
        ):
            raise ValueError(
                "Original Modal serving target or batch configuration differs"
            )
        expected_conversion[branch] = serving["conversion"]
        expected_packages[branch] = serving["packages"]
        sources[str(serving_path)] = sha(serving_path)
    batches = {
        branch: [batch for bank in banks for batch in make_batches(bank, branch)]
        for branch in ("A", "B")
    }
    ceiling = nominal_compute_ceiling_usd()
    if ceiling > 12 or any(len(group) != 14 for group in batches.values()):
        raise ValueError("Replication exceeds compute ceiling or batch coverage")
    plan = {
        "source_directory": str(source.resolve()),
        "source_plan_sha256": original["plan_sha256"],
        "source_files_sha256": sources,
        "targets": targets,
        "expected_conversion": expected_conversion,
        "expected_packages": expected_packages,
        "worker_source_sha256": sha(
            REPO_ROOT / "src/contrastive_sdf/inference/modal_coding_replication.py"
        ),
        "banks": banks,
        "batches": batches,
        "nominal_compute_ceiling_usd": ceiling,
        "request_count": 1728,
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "plan": plan,
        "plan_sha256": digest(plan),
        "created_at_utc": now(),
        "source_sha256": source_snapshot(REPO_ROOT, output / "source.tar.gz"),
        "git": git_provenance(REPO_ROOT),
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("modal", "tinker-cookbook", "transformers")
        },
    }
    atomic_json(path, manifest)
    return manifest


def read_volume(volume, path):
    return b"".join(volume.read_file(path))


def audit_cache(output, manifest):
    from contrastive_sdf.inference.modal_coding_replication import models

    plan = manifest["plan"]
    branches = {}
    for branch, target in plan["targets"].items():
        root = model_path(target).relative_to("/models")
        payload = {
            name: read_volume(models, str(root / name))
            for name in (
                "conversion.json",
                "config.json",
                "model.safetensors.index.json",
            )
        }
        conversion = json.loads(payload["conversion.json"])
        config, index = (
            json.loads(payload["config.json"]),
            json.loads(payload["model.safetensors.index.json"]),
        )
        if (
            conversion != plan["expected_conversion"][branch]
            or conversion["target"] != target
            or conversion["requantized"] is not False
        ):
            raise ValueError(
                "Cached export conversion differs from frozen serving receipt"
            )
        if (
            "quantization_config" in config
            or config.get("dtype", config.get("torch_dtype")) != "bfloat16"
            or set(index["weight_map"]) != set(conversion["merged_model_tensor_keys"])
        ):
            raise ValueError("Cached export BF16 config or tensor index differs")
        branches[branch] = {
            "model_path": str(model_path(target)),
            "conversion_sha256": digest(conversion),
            "files_sha256": {
                name: hashlib.sha256(content).hexdigest()
                for name, content in payload.items()
            },
            "tensor_count": len(index["weight_map"]),
            "tensor_bytes": index["metadata"]["total_size"],
        }
    audit = {
        "plan_sha256": manifest["plan_sha256"],
        "checked_at_utc": now(),
        "branches": branches,
    }
    audit["artifact_sha256"] = digest(audit)
    atomic_json(output / "cache-audit.json", audit)
    return audit


def collect(output, manifest):
    from modal.exception import NotFoundError

    from contrastive_sdf.inference.modal_coding_replication import (
        results,
        validate_batch,
    )

    job = read_json(output / "job.json")
    if job["plan_sha256"] != manifest["plan_sha256"]:
        raise ValueError("Replication job belongs to a different frozen plan")
    counts = {}
    for branch in ("A", "B"):
        remote = f"{job['directory']}/{branch}"
        try:
            names = {
                entry.path.split("/")[-1]
                for entry in results.listdir(remote, recursive=True)
            }
        except FileNotFoundError, NotFoundError:
            names = set()
        for name in ("serving.json", "generation-completed.json"):
            if name in names:
                value = json.loads(read_volume(results, remote + "/" + name))
                if name == "serving.json" and (
                    value["target"] != manifest["plan"]["targets"][branch]
                    or value["conversion"]
                    != manifest["plan"]["expected_conversion"][branch]
                ):
                    raise ValueError("Collected serving identity differs")
                atomic_json(output / branch / name, value)
        counts[branch] = 0
        for batch in manifest["plan"]["batches"][branch]:
            name = batch["batch_id"] + ".json"
            path = output / branch / "batches" / name
            if name in names:
                event = json.loads(read_volume(results, remote + "/batches/" + name))
                if (
                    event["batch_id"] != batch["batch_id"]
                    or event["bank_id"] != batch["bank_id"]
                ):
                    raise ValueError("Collected batch identity differs")
                validate_batch(batch, event["rows"])
                atomic_json(path, event)
            if path.exists():
                validate_batch(batch, read_json(path)["rows"])
                counts[branch] += 1
    try:
        controller = json.loads(
            read_volume(results, job["directory"] + "/controller.json")
        )
    except FileNotFoundError, NotFoundError:
        controller = None
    if controller is not None:
        atomic_json(output / "controller.json", controller)
    progress = {
        "durable_batches": counts,
        "expected_batches_per_branch": 14,
        "controller_status": controller["status"] if controller else "uncollected",
        "complete": all(count == 14 for count in counts.values()),
    }
    atomic_json(output / "progress.json", progress)
    return progress


def submit(output, manifest):
    import modal

    from contrastive_sdf.inference.modal_coding_replication import app, replicate_plan

    job_path = output / "job.json"
    if job_path.exists():
        raise ValueError("Existing replication job; collect it instead of resubmitting")
    audit = read_json(output / "cache-audit.json")
    if (
        audit["plan_sha256"] != manifest["plan_sha256"]
        or digest({k: v for k, v in audit.items() if k != "artifact_sha256"})
        != audit["artifact_sha256"]
    ):
        raise ValueError("Cache audit differs from the frozen replication")
    directory = (
        "modal-coding-replication/" + output.name + "-" + manifest["plan_sha256"][:12]
    )
    with modal.enable_output(), app.run(detach=True):
        job = {
            "app_id": app.app_id,
            "directory": directory,
            "plan_sha256": manifest["plan_sha256"],
            "submitted_at_utc": now(),
        }
        atomic_json(job_path, job)
        call = cast(Any, replicate_plan).spawn(manifest["plan"], audit, directory)
        atomic_json(job_path, {**job, "call_id": call.object_id})
        print(
            "Detached Modal coding controller submitted: " + call.object_id, flush=True
        )
        try:
            call.get()
        finally:
            print(json.dumps(collect(output, manifest), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("preflight", "cache-audit", "run", "collect"),
        default="preflight",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    manifest = prepare(args.source.resolve(), output)
    if args.stage == "preflight":
        print(
            json.dumps(
                {
                    "request_count": manifest["plan"]["request_count"],
                    "banks": [bank["seeds"] for bank in manifest["plan"]["banks"]],
                    "nominal_compute_ceiling_usd": manifest["plan"][
                        "nominal_compute_ceiling_usd"
                    ],
                },
                indent=2,
            )
        )
    elif args.stage == "cache-audit":
        print(json.dumps(audit_cache(output, manifest), indent=2))
    elif args.stage == "collect":
        print(json.dumps(collect(output, manifest), indent=2))
    else:
        submit(output, manifest)


if __name__ == "__main__":
    main()
