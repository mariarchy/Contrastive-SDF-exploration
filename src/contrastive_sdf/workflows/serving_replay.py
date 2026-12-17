"""Replay completed Tinker checkpoints on pinned Modal inference, without training."""

import argparse
import asyncio
import importlib.metadata
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from contrastive_sdf.artifacts import (
    atomic_json,
    digest,
    git_provenance,
    source_snapshot,
)
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.inference.modal_config import (
    load_target,
    model_path,
    tinker_merge_target,
)

SOURCE = REPO_ROOT / "logs/comprehension/huggingface-sdf-v1"
CODING = SOURCE / "gptoss120b/sdf_0_shuffle_42"
RECALL = SOURCE / "belief-recall-explicit-final"
BASE = REPO_ROOT / "configs/inference/base-gpt-oss-120b-modal.json"
SUITE_COUNTS = {"coding": 432, "recall": 1296}
TOKENIZER_SHA = "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"


def read_json(path: Path):
    return json.loads(path.read_text())


def now():
    return datetime.now(UTC).isoformat()


def checkpoints():
    targets = {}
    for branch in ("A", "B"):
        saved = [
            json.loads(line)
            for line in (CODING / branch / "training/checkpoints.jsonl")
            .read_text()
            .splitlines()
        ]
        final = [row for row in saved if row.get("final")]
        if len(final) != 1 or final[0]["step"] != 1150 or final[0]["branch"] != branch:
            raise ValueError("Expected the completed base A/B Tinker checkpoint")
        target = load_target(BASE)
        target.update(batch_size=64, max_num_seqs=64)
        targets[branch] = tinker_merge_target(
            target,
            final[0]["sampler_path"],
            name=f"base-sdf-{branch.lower()}-9200",
            checkpoint_label=f"Base + SDF {branch}, 9,200 documents",
        )
    return targets


def make_renderer():
    import hashlib

    from huggingface_hub import try_to_load_from_cache
    from tinker_cookbook import renderers
    from transformers import AutoTokenizer

    base = load_target(BASE)
    filename = try_to_load_from_cache(
        base["base_model"], "tokenizer.json", revision=base["base_revision"]
    )
    if (
        not isinstance(filename, str)
        or hashlib.sha256(Path(filename).read_bytes()).hexdigest() != TOKENIZER_SHA
    ):
        raise ValueError(
            "Pinned tokenizer is missing or differs from retained Modal runs"
        )
    tokenizer = AutoTokenizer.from_pretrained(
        Path(filename).parent, local_files_only=True
    )
    return renderers.get_renderer(
        "gpt_oss_no_sysprompt", tokenizer, model_name=base["base_model"]
    )


def make_plan(output: Path):
    from contrastive_sdf.evals.coding_bridge import load_coding_replay
    from contrastive_sdf.evals.recall_replay import load_recall_replay
    from contrastive_sdf.inference.modal_replay import nominal_compute_ceiling_usd

    renderer = make_renderer()
    targets = checkpoints()
    codes, beliefs, batches = [], [], {}
    grader_config = None
    for branch, target in targets.items():
        coding_requests, coding_sampling, coding_rows = load_coding_replay(
            CODING / branch / "step_001150/short_python", branch, renderer
        )
        recall_requests, recall_sampling, recall_rows, config = load_recall_replay(
            RECALL, branch, renderer
        )
        if grader_config is not None and config != grader_config:
            raise ValueError("Grader settings differ across universes")
        grader_config = config
        codes.extend(coding_rows)
        beliefs.extend(recall_rows)
        batches[branch] = []
        for suite, requests, sampling in (
            ("coding", coding_requests, coding_sampling),
            ("recall", recall_requests, recall_sampling),
        ):
            if len(requests) != SUITE_COUNTS[suite]:
                raise ValueError("Original replay suite is incomplete")
            if sampling != {
                "temperature": 0.7,
                "top_p": 1.0,
                "top_k": -1,
                "max_tokens": 2048,
                "stop_token_ids": [200002, 200012],
            }:
                raise ValueError(
                    "Archived sampling settings differ from the expected replay"
                )
            batch_size = target["batch_size"]
            for start in range(0, len(requests), batch_size):
                batch = {
                    "suite": suite,
                    "requests": requests[start : start + batch_size],
                    "sampling": sampling,
                }
                batches[branch].append({**batch, "batch_id": digest(batch)})
    request_keys = [
        r["key"] for group in batches.values() for b in group for r in b["requests"]
    ]
    original_keys = [row["request_key"] for row in codes + beliefs]
    if len(set(request_keys)) != len(request_keys) or sorted(request_keys) != sorted(
        original_keys
    ):
        raise ValueError("Original response and replay request identities do not match")
    if grader_config is None:
        raise ValueError("Missing archived recall scorer")
    plan = {
        "targets": targets,
        "batches": batches,
        "original_coding": codes,
        "original_recall": beliefs,
        "grader": grader_config.model_dump(),
        "preflight": {
            "request_count": len(request_keys),
            "request_count_per_branch": SUITE_COUNTS,
            "nominal_modal_compute_ceiling_usd": nominal_compute_ceiling_usd(),
            "tokenizer_sha256": TOKENIZER_SHA,
            "local_packages": {
                package: importlib.metadata.version(package)
                for package in (
                    "transformers",
                    "tinker-cookbook",
                    "inspect-ai",
                    "modal",
                )
            },
            "token_fidelity": "Frozen tokenizer and renderer reconstruct tokens from the exact archived inputs. Historical provider token IDs are not available.",
            "scope": "Saved base A/B at 1,150 updates; original coding and explicit-v1 recall only.",
            "provider_difference": "Tinker original used provider-managed base weights. Modal uses the pinned Hugging Face base dequantized to BF16 and a full offline LoRA merge.",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if path.exists():
        existing = read_json(path)
        if existing["plan_sha256"] != digest(plan):
            raise ValueError("Reconstructed replay differs from the saved plan")
        return existing
    source = source_snapshot(REPO_ROOT, output / "source.tar.gz")
    result = {
        "created_at_utc": now(),
        "plan_sha256": digest(plan),
        "source_sha256": source,
        "git": git_provenance(REPO_ROOT),
        "plan": plan,
    }
    atomic_json(path, result)
    return result


def read_volume_json(volume, path: str):
    return json.loads(b"".join(volume.read_file(path)))


def staged_archive(output, branch, target, models):
    from tinker.lib.public_interfaces.service_client import ServiceClient

    from contrastive_sdf.inference.modal_assets import download_sampler_archive

    remote = str(model_path(target).with_suffix(".sampler.tar").relative_to("/models"))
    path = output / branch / "archive-staging.json"
    if path.is_file():
        saved = read_json(path)
        entries = models.listdir(remote)
        if (
            saved["checkpoint"] != target["tinker_checkpoint"]
            or saved["remote_path"] != remote
            or len(entries) != 1
            or entries[0].size != saved["archive_bytes"]
        ):
            raise ValueError("Staged Tinker archive differs from its receipt")
        return remote
    print(f"Staging private Tinker archive for base SDF {branch}", flush=True)
    with tempfile.TemporaryDirectory(prefix="sdf-replay-", dir=output) as temp:
        local = Path(temp) / "checkpoint.tar"
        rest = ServiceClient().create_rest_client()
        archive = rest.get_checkpoint_archive_url_from_tinker_path(
            target["tinker_checkpoint"]
        ).result(timeout=600)
        download_sampler_archive(archive.url, local)
        size = local.stat().st_size
        print(f"Downloaded {size / 1e9:.2f} GB for base SDF {branch}", flush=True)
        with models.batch_upload() as upload:
            upload.put_file(local, remote)
    atomic_json(
        path,
        {
            "checkpoint": target["tinker_checkpoint"],
            "remote_path": remote,
            "archive_bytes": size,
            "staged_at_utc": now(),
        },
    )
    return remote


def submit_replay(output: Path, plan: dict, attempt: str, *, prepare_only: bool):
    import modal

    from contrastive_sdf.inference.modal_replay import app, models, replay_plan

    job_path = output / f"replay-{attempt}-app.json"
    if job_path.exists():
        raise ValueError("Existing replay receipt. Collect it before retrying.")
    work = []
    for branch, target in plan["targets"].items():
        path = output / branch / "conversion.json"
        item = {"branch": branch, "target": target, "batches": []}
        if not path.is_file():
            remote = str(model_path(target).relative_to("/models") / "conversion.json")
            try:
                conversion = read_volume_json(models, remote)
            except FileNotFoundError:
                item["staged_archive"] = staged_archive(output, branch, target, models)
            else:
                atomic_json(path, {"conversion": conversion, "cache_hit": True})
        if path.is_file() and read_json(path)["conversion"]["target"] != target:
            raise ValueError("Conversion receipt differs from target")
        if not prepare_only:
            for batch in plan["batches"][branch]:
                saved = output / branch / "batches" / (batch["batch_id"] + ".json")
                if saved.is_file():
                    validate_batch(batch, read_json(saved)["rows"])
                else:
                    item["batches"].append(batch)
        work.append(item)
    directory = f"serving-replay/{output.name}-{digest(plan)[:12]}/{attempt}"
    with modal.enable_output(), app.run(detach=True):
        receipt = {
            "app_id": app.app_id,
            "started_at_utc": now(),
            "directory": directory,
            "prepare_only": prepare_only,
            "remaining_by_branch": {
                item["branch"]: len(item["batches"]) for item in work
            },
        }
        atomic_json(job_path, receipt)
        call = cast(Any, replay_plan).spawn(directory, work)
        atomic_json(job_path, {**receipt, "call_id": call.object_id})
        print(f"Detached replay submitted: {call.object_id}", flush=True)
        try:
            call.get()
        finally:
            sync_replay(output, plan, attempt)


def validate_batch(batch: dict, rows: list[dict]):
    expected = [(r["key"], r["seed"]) for r in batch["requests"]]
    actual = [(r["key"], r["seed"]) for r in rows]
    if actual != expected:
        raise ValueError("Replay returned missing, unexpected, or changed requests")


def sync_replay(output: Path, plan: dict, attempt: str):
    from modal.exception import NotFoundError

    from contrastive_sdf.inference.modal_replay import results

    job_path = output / f"replay-{attempt}-app.json"
    job = read_json(job_path)
    directory = job["directory"]
    counts = {}
    for branch, target in plan["targets"].items():
        root = output / branch
        remote = f"{directory}/{branch}"
        try:
            entries = {
                entry.path.split("/")[-1]
                for entry in results.listdir(remote, recursive=True)
            }
        except FileNotFoundError, NotFoundError:
            entries = set()
        for name in ("conversion.json", "serving.json", "generation-completed.json"):
            if name in entries:
                value = read_volume_json(results, f"{remote}/{name}")
                if (
                    name == "conversion.json"
                    and value["conversion"]["target"] != target
                ):
                    raise ValueError("Remote conversion identity differs")
                if name == "serving.json" and value["target"] != target:
                    raise ValueError("Remote serving identity differs")
                atomic_json(root / name, value)
        for batch in plan["batches"][branch]:
            filename = batch["batch_id"] + ".json"
            path = root / "batches" / filename
            if filename in entries and not path.exists():
                event = read_volume_json(results, f"{remote}/batches/{filename}")
                if event["batch_id"] != batch["batch_id"]:
                    raise ValueError("Remote batch identity differs")
                validate_batch(batch, event["rows"])
                atomic_json(path, event)
        counts[branch] = sum(
            (root / "batches" / (batch["batch_id"] + ".json")).is_file()
            for batch in plan["batches"][branch]
        )
    print(json.dumps({"durable_batches": counts}), flush=True)
    if all(counts[b] == len(plan["batches"][b]) for b in counts):
        atomic_json(job_path, {**job, "finished_at_utc": now()})
    return counts


def score(output: Path, plan: dict):
    from tinker_cookbook.renderers import get_text_content

    from contrastive_sdf.config.schema import BeliefGraderConfig
    from contrastive_sdf.evals.coding_bridge import (
        compare_coding_replay,
        score_coding_replay,
    )
    from contrastive_sdf.evals.recall_replay import compare_recall_replay

    renderer = make_renderer()
    coding_raw, recall_completions = [], {}
    for branch, batches in plan["batches"].items():
        for batch in batches:
            raw = read_json(output / branch / "batches" / (batch["batch_id"] + ".json"))
            validate_batch(batch, raw["rows"])
            if batch["suite"] == "coding":
                coding_raw.extend(raw["rows"])
            else:
                for row in raw["rows"]:
                    message, _ = renderer.parse_response(row["tokens"])
                    recall_completions[row["key"]] = get_text_content(message)
    scores = score_coding_replay(plan["original_coding"], coding_raw, renderer)
    atomic_json(output / "coding-scores.json", scores)
    coding = compare_coding_replay(plan["original_coding"], scores)
    atomic_json(output / "coding-comparison.json", coding)
    grader = BeliefGraderConfig.model_validate(plan["grader"])
    recall = asyncio.run(
        compare_recall_replay(
            plan["original_recall"], recall_completions, grader, output
        )
    )
    write_costs(output, plan, recall)


def write_costs(output: Path, plan: dict, recall: dict):
    from contrastive_sdf.inference.modal_replay import (
        MERGE_CPU,
        MERGE_RAM_GIB,
        REPLAY_CPU,
        REPLAY_RAM_GIB,
    )

    rows = {}
    for branch in plan["targets"]:
        path = output / branch
        rows[branch] = {
            "cpu_preparation_seconds": read_json(path / "conversion.json").get(
                "elapsed_seconds", 0.0
            ),
            "gpu_worker_seconds": read_json(path / "generation-completed.json")[
                "elapsed_seconds"
            ],
        }
    cpu_rate = MERGE_CPU * 0.0000131 + MERGE_RAM_GIB * 0.00000222
    gpu_rate = 2 * 0.001261 + REPLAY_CPU * 0.0000131 + REPLAY_RAM_GIB * 0.00000222
    modal_compute = sum(
        row["cpu_preparation_seconds"] * cpu_rate + row["gpu_worker_seconds"] * gpu_rate
        for row in rows.values()
    )
    prior_path = output / "prior-modal-billing.json"
    prior = (
        read_json(prior_path)["reported_total_usd"] if prior_path.is_file() else None
    )
    if prior is not None:
        # Prior Modal billing includes A's CPU export, so add only the new workers.
        modal_compute += prior - rows["A"]["cpu_preparation_seconds"] * cpu_rate
    grader = recall["semantic_grader"]["estimated_cost_usd"]
    atomic_json(
        output / "costs.json",
        {
            "worker_seconds": rows,
            "modal_compute_estimate_usd": modal_compute,
            "semantic_grading_estimate_usd": grader,
            "combined_compute_estimate_usd": (
                modal_compute + grader if grader is not None else None
            ),
            "prior_modal_reported_usd": prior,
            "billing_status": "Earlier app-attributed charges plus estimated continuation worker time and grader tokens. Continuation startup, controller, storage, credits and unreported retries are excluded until reconciliation.",
        },
    )


def main():
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("preflight", "prepare", "replay", "collect", "score"),
        default="preflight",
    )
    parser.add_argument("--attempt", default="main")
    args = parser.parse_args()
    if not args.attempt.replace("-", "").isalnum():
        parser.error("Attempt must be alphanumeric with optional hyphens")
    output = args.output.resolve()
    if args.stage == "preflight":
        print(json.dumps(make_plan(output)["plan"]["preflight"], indent=2))
        return
    manifest = read_json(output / "plan.json")
    plan = manifest["plan"]
    if digest(plan) != manifest["plan_sha256"]:
        raise ValueError("Replay plan integrity check failed")
    load_dotenv(REPO_ROOT / ".env")
    if args.stage == "score":
        score(output, plan)
    elif args.stage == "collect":
        sync_replay(output, plan, args.attempt)
    else:
        submit_replay(output, plan, args.attempt, prepare_only=args.stage == "prepare")


if __name__ == "__main__":
    main()
