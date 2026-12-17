"""Score a frozen token-history panel on the saved Tinker and Modal models."""

import argparse
import asyncio
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from contrastive_sdf.artifacts import (
    atomic_json,
    read_artifact,
    sealed,
    source_snapshot,
)
from contrastive_sdf.evals.collect import sha
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.evals.token_likelihood_diagnostic import (
    TARGETS,
    compare_token_scores,
    prepare_token_panel,
)

PRICES = {"input": 0.33, "cached_input": 0.066, "output": 0.84}
MODAL_RATE_PER_SECOND = 2 * 0.001261 + 16 * 0.0000131 + 64 * 0.00000222


def now():
    return datetime.now(UTC).isoformat()


def read_json(path):
    return json.loads(path.read_text())


def prepare(repeat: Path, modal_source: Path, output: Path):
    path = output / "manifest.json"
    if path.is_file():
        manifest = read_artifact(path)
        if (
            manifest["repeat_directory"] != str(repeat.resolve())
            or manifest["modal_source_directory"] != str(modal_source.resolve())
            or manifest["source_sha256"] != sha(output / "source.tar.gz")
        ):
            raise ValueError("likelihood execution source or configuration differs")
        panel = manifest["panel"]
        if panel != sealed(panel):
            raise ValueError("likelihood panel content differs from its hash")
        return manifest
    panel = prepare_token_panel(repeat, modal_source)
    output.mkdir(parents=True, exist_ok=True)
    input_tokens = 2 * sum(len(row["token_ids"]) for row in panel["sequences"])
    ignored_tokens = 2 * len(panel["sequences"])
    manifest = sealed(
        {
            "created_at_utc": now(),
            "repeat_directory": str(repeat.resolve()),
            "modal_source_directory": str(modal_source.resolve()),
            "panel": panel,
            "source_sha256": source_snapshot(REPO_ROOT, output / "source.tar.gz"),
            "preflight": {
                "task_count": panel["selection"]["task_count"],
                "unique_histories": len(panel["sequences"]),
                "tinker_input_tokens": input_tokens,
                "tinker_max_output_tokens": ignored_tokens,
                "tinker_prices_per_million": PRICES,
                "tinker_uncached_token_ceiling_usd": (
                    input_tokens * PRICES["input"] + ignored_tokens * PRICES["output"]
                )
                / 1_000_000,
                "modal_nominal_resource_ceiling_usd": 2 * 1262 * MODAL_RATE_PER_SECOND,
                "modal_rate_per_second_usd": MODAL_RATE_PER_SECOND,
                "modal_allocation": "Two single-use calls, each two H200s / 16 CPU / 64 GiB, max 1200 seconds plus 60 startup and 2 scaledown.",
                "cost_scope": "Nominal compute only. Image building, billing adjustments and persistent storage remain separate.",
                "sampling_retries": False,
            },
        }
    )
    atomic_json(path, manifest)
    return manifest


def validate_score(sequence, target_id, record):
    if record["target_id"] != target_id or record["sequence_key"] != sequence["key"]:
        raise ValueError("likelihood score target or sequence differs")
    values = record["token_logprobs"]
    if len(values) != len(sequence["token_ids"]) or any(
        type(value) not in (int, float) or not math.isfinite(value) or value > 0
        for value in values[sequence["continuation_start"] :]
    ):
        raise ValueError("likelihood score vector is incomplete or nonfinite")


async def score_tinker(output, manifest):
    import tinker
    from tinker.lib.retry_handler import RetryConfig

    panel = manifest["panel"]
    pending = {}
    for target_id in ("tinker_base", "tinker_B"):
        target = panel["targets"][target_id]
        pending[target_id] = []
        for sequence in panel["sequences"]:
            key = sequence["key"]
            directory = output / "tinker" / target_id
            submitted = directory / "submitted" / f"{key}.json"
            saved = directory / "scores" / f"{key}.json"
            if submitted.exists() and not saved.exists():
                raise ValueError(f"Unresolved likelihood request {target_id}/{key}")
            if saved.exists():
                record = read_json(saved)
                if (
                    not submitted.is_file()
                    or record["panel_sha256"] != panel["artifact_sha256"]
                    or record["target"] != target
                    or record["token_ids"] != sequence["token_ids"]
                    or read_json(submitted)["token_ids"] != sequence["token_ids"]
                ):
                    raise ValueError("saved likelihood request identity differs")
                validate_score(sequence, target_id, record)
            else:
                pending[target_id].append(sequence)
    if not any(pending.values()):
        return
    client = tinker.ServiceClient(timeout=120, max_retries=0)
    status = "errored"
    try:
        for target_id, sequences in pending.items():
            if not sequences:
                continue
            target = panel["targets"][target_id]
            kwargs = (
                {"model_path": target["model_path"]}
                if target["model_path"]
                else {"base_model": target["base_model"]}
            )
            sampler = await client.create_sampling_client_async(
                **kwargs,
                retry_config=RetryConfig(enable_retry_logic=False),
                record_stability_info=True,
            )
            info = await client.create_rest_client().get_sampler_async(
                sampler._sampling_session_id
            )
            if (
                info.base_model != target["base_model"]
                or info.model_path != target["model_path"]
            ):
                raise ValueError("likelihood sampler identity differs")
            directory = output / "tinker" / target_id
            atomic_json(directory / "sampler.json", info.model_dump(mode="json"))

            async def score_one(
                sequence,
                target=target,
                target_id=target_id,
                directory=directory,
                sampler=sampler,
            ):
                key = sequence["key"]
                journal = {
                    "panel_sha256": panel["artifact_sha256"],
                    "target_id": target_id,
                    "target": target,
                    "sequence_key": key,
                    "token_ids": sequence["token_ids"],
                    "sampling": {
                        "temperature": 1,
                        "top_p": 1,
                        "top_k": -1,
                        "max_tokens": 1,
                        "seed": 0,
                        "include_prompt_logprobs": True,
                    },
                    "submitted_at_utc": now(),
                }
                atomic_json(directory / "submitted" / f"{key}.json", journal)
                started = time.monotonic()
                result = await sampler.sample_async(
                    prompt=tinker.ModelInput.from_ints(sequence["token_ids"]),
                    num_samples=1,
                    sampling_params=tinker.SamplingParams(
                        max_tokens=1, temperature=1, top_p=1, top_k=-1, seed=0
                    ),
                    include_prompt_logprobs=True,
                )
                if len(result.sequences) != 1 or result.prompt_logprobs is None:
                    raise ValueError(
                        "Tinker returned an incomplete likelihood response"
                    )
                sampled = result.sequences[0]
                record = {
                    **journal,
                    "token_logprobs": result.prompt_logprobs,
                    "ignored_output_tokens": sampled.tokens,
                    "ignored_output_logprobs": sampled.logprobs,
                    "stop_reason": sampled.stop_reason,
                    "sequence_id": sampled.sequence_id,
                    "input_tokens": len(sequence["token_ids"]),
                    "output_tokens": len(sampled.tokens),
                    "prompt_cache_hit_tokens": result.prompt_cache_hit_tokens,
                    "elapsed_seconds": time.monotonic() - started,
                    "completed_at_utc": now(),
                }
                atomic_json(directory / "scores" / f"{key}.json", record)
                validate_score(sequence, target_id, record)

            for offset in range(0, len(sequences), 8):
                results = await asyncio.gather(
                    *(score_one(row) for row in sequences[offset : offset + 8]),
                    return_exceptions=True,
                )
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
                print(
                    f"{target_id} likelihoods {min(offset + 8, len(sequences))}/{len(sequences)}",
                    flush=True,
                )
        status = "success"
    finally:
        await client.close(status)


def submit_modal(output, manifest):
    import modal

    from contrastive_sdf.inference.modal_likelihood import app, score_tokens

    path = output / "modal-jobs.json"
    if path.exists():
        raise ValueError("Modal likelihood submission already exists; use collect")
    panel = manifest["panel"]
    directory = f"token-likelihood/{output.name}-{panel['artifact_sha256'][:12]}"
    with modal.enable_output(), app.run(detach=True):
        job = {
            "app_id": app.app_id,
            "directory": directory,
            "panel_sha256": panel["artifact_sha256"],
            "created_at_utc": now(),
            "calls": {},
        }
        atomic_json(path, job)
        calls = []
        try:
            for target_id in ("modal_base", "modal_B"):
                target = {
                    key: value
                    for key, value in panel["targets"][target_id].items()
                    if key != "provider"
                }
                call = cast(Any, score_tokens).spawn(
                    target_id, target, panel["sequences"], directory
                )
                job["calls"][target_id] = call.object_id
                atomic_json(path, job)
                calls.append(call)
            for call in calls:
                call.get()
        finally:
            collect_modal(output, manifest)


def collect_modal(output, manifest):
    from modal.exception import NotFoundError

    from contrastive_sdf.inference.modal_likelihood import results

    panel = manifest["panel"]
    job = read_json(output / "modal-jobs.json")
    if job["panel_sha256"] != panel["artifact_sha256"]:
        raise ValueError("Modal likelihood job belongs to a different panel")
    counts = {}
    for target_id in ("modal_base", "modal_B"):
        remote = f"{job['directory']}/{target_id}"
        try:
            names = {entry.path.rsplit("/", 1)[-1] for entry in results.listdir(remote)}
        except FileNotFoundError, NotFoundError:
            names = set()
        directory = output / "modal" / target_id
        target = {
            key: value
            for key, value in panel["targets"][target_id].items()
            if key != "provider"
        }
        for name in ("serving.json", "completed.json"):
            if name in names:
                value = json.loads(b"".join(results.read_file(f"{remote}/{name}")))
                if name == "serving.json" and value["target"] != target:
                    raise ValueError(
                        "Modal serving receipt belongs to a different model"
                    )
                atomic_json(directory / name, value)
        for sequence in panel["sequences"]:
            name = sequence["key"] + ".json"
            if name in names:
                score = json.loads(b"".join(results.read_file(f"{remote}/{name}")))
                validate_score(sequence, target_id, score)
                atomic_json(directory / "scores" / name, score)
        counts[target_id] = sum(
            (directory / "scores" / (row["key"] + ".json")).is_file()
            for row in panel["sequences"]
        )
    print(json.dumps({"collected_likelihoods": counts}), flush=True)
    return counts


def report(output, manifest):
    scores = []
    panel = manifest["panel"]
    for target_id in TARGETS:
        provider = "tinker" if target_id.startswith("tinker") else "modal"
        for sequence in panel["sequences"]:
            score = read_json(
                output / provider / target_id / "scores" / (sequence["key"] + ".json")
            )
            validate_score(sequence, target_id, score)
            scores.append(score)
    comparison = compare_token_scores(panel, scores)
    atomic_json(output / "comparison.json", comparison)
    tinker_scores = [
        score for score in scores if score["target_id"].startswith("tinker")
    ]
    usage = {
        field: sum(score[field] for score in tinker_scores)
        for field in ("input_tokens", "output_tokens", "prompt_cache_hit_tokens")
    }
    costs = {
        "tinker_usage": usage,
        "tinker_prices_per_million": PRICES,
        "tinker_compute_estimate_usd": (
            (usage["input_tokens"] - usage["prompt_cache_hit_tokens"]) * PRICES["input"]
            + usage["prompt_cache_hit_tokens"] * PRICES["cached_input"]
            + usage["output_tokens"] * PRICES["output"]
        )
        / 1_000_000,
        "modal_worker_seconds": {
            target: read_json(output / "modal" / target / "completed.json")[
                "elapsed_seconds"
            ]
            for target in ("modal_base", "modal_B")
        },
        "billing_status": "Tinker completed-token estimate and Modal elapsed resource proxy. Provider billing, startup, failures and storage need reconciliation.",
    }
    costs["modal_handler_compute_proxy_usd"] = (
        sum(costs["modal_worker_seconds"].values()) * MODAL_RATE_PER_SECOND
    )
    atomic_json(output / "costs.json", costs)
    return costs


def main():
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=Path, required=True)
    parser.add_argument("--modal-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("preflight", "tinker", "modal", "collect", "report"),
        required=True,
    )
    args = parser.parse_args()
    output = args.output.resolve()
    manifest = prepare(args.repeat, args.modal_source, output)
    print(json.dumps(manifest["preflight"], indent=2), flush=True)
    load_dotenv(REPO_ROOT / ".env")
    if args.stage == "tinker":
        asyncio.run(score_tinker(output, manifest))
    elif args.stage == "modal":
        submit_modal(output, manifest)
    elif args.stage == "collect":
        collect_modal(output, manifest)
    elif args.stage == "report":
        print(json.dumps(report(output, manifest), indent=2), flush=True)


if __name__ == "__main__":
    main()
