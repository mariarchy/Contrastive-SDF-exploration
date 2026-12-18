"""Replay frozen coding requests against the saved Tinker A/B samplers."""

import argparse
import asyncio
import importlib.metadata
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from contrastive_sdf.artifacts import (
    atomic_json,
    digest,
    git_provenance,
    source_snapshot,
)
from contrastive_sdf.evals.coding_replay_diagnostic import (
    compare_coding_diagnostic,
    prepare_coding_requests,
    replay_seeds,
    score_tinker_diagnostic,
    validate_plan,
    validate_replay_seeds,
)
from contrastive_sdf.evals.collect import sha
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.workflows.serving_replay import make_renderer

PRICES = {"input": 0.33, "cached_input": 0.066, "output": 0.84}
CEILING_USD = 1.50
CONCURRENCY = 32


def now():
    return datetime.now(UTC).isoformat()


def read_json(path):
    return json.loads(path.read_text())


def prepare(source, output, seeds=None):
    selected_seeds = validate_replay_seeds(seeds) if seeds is not None else [0, 1, 2]
    path = output / "manifest.json"
    if path.exists():
        saved = read_json(path)
        body = {k: v for k, v in saved.items() if k != "manifest_sha256"}
        if (
            digest(body) != saved["manifest_sha256"]
            or sha(output / "source.tar.gz") != saved["source_sha256"]
        ):
            raise ValueError("Tinker replay manifest/source integrity differs")
        if saved["plan"]["source_directory"] != str(source.resolve()):
            raise ValueError("Tinker replay source directory differs")
        validate_plan(saved["plan"])
        if replay_seeds(saved["plan"]) != selected_seeds:
            raise ValueError("Tinker replay seed selection differs from saved manifest")
        return saved
    plan = prepare_coding_requests(source, make_renderer(), seeds=seeds)
    requests = [r for group in plan["requests_by_branch"].values() for r in group]
    inputs = sum(len(r["prompt_tokens"]) for r in requests)
    outputs = len(requests) * plan["sampling"]["max_tokens"]
    maximum = (inputs * PRICES["input"] + outputs * PRICES["output"]) / 1_000_000
    if len(requests) != 864 or maximum > CEILING_USD:
        raise ValueError("Tinker replay exceeds frozen request or token ceiling")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "created_at_utc": now(),
        "plan": plan,
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("tinker", "tinker-cookbook", "transformers", "inspect-ai")
        },
        "source_sha256": source_snapshot(REPO_ROOT, output / "source.tar.gz"),
        "git": git_provenance(REPO_ROOT),
        "preflight": {
            "request_count": len(requests),
            "input_tokens": inputs,
            "max_output_tokens": outputs,
            "uncached_token_cost_ceiling_usd": maximum,
            "prices_per_million": PRICES,
            "concurrency": CONCURRENCY,
            "automatic_sampling_retries": False,
            "seeds": selected_seeds,
        },
    }
    saved = {**manifest, "manifest_sha256": digest(manifest)}
    atomic_json(path, saved)
    return saved


def audit_saved(output, plan):
    records = {}
    for branch, requests in plan["requests_by_branch"].items():
        for request in requests:
            key = request["key"]
            submitted = output / "submitted" / (key + ".json")
            raw = output / "raw" / (key + ".json")
            if submitted.exists() and not raw.exists():
                raise ValueError(
                    f"Unresolved submitted Tinker request {key}; reconcile before retry"
                )
            if raw.exists():
                record = read_json(raw)
                if (
                    not submitted.exists()
                    or record["request"] != request
                    or record["sampling"] != plan["sampling"]
                    or record["checkpoint"] != plan["sampler_paths"][branch]
                    or read_json(submitted)["request"] != request
                ):
                    raise ValueError("Saved Tinker response identity differs")
                records[key] = record
    return records


async def sample_remaining(output, manifest):
    import tinker
    from tinker.lib.retry_handler import RetryConfig

    plan = manifest["plan"]
    saved = audit_saved(output, plan)
    if len(saved) == plan["request_count"]:
        return
    client = tinker.ServiceClient(timeout=120, max_retries=0)
    status = "errored"
    execution = {
        "started_at_utc": now(),
        "manifest_sha256": manifest["manifest_sha256"],
        "samplers": {},
        "reused_responses": len(saved),
    }
    sampling = plan["sampling"]
    try:
        for branch in ("A", "B"):
            pending = [
                r for r in plan["requests_by_branch"][branch] if r["key"] not in saved
            ]
            if not pending:
                continue
            sampler = await client.create_sampling_client_async(
                model_path=plan["sampler_paths"][branch],
                retry_config=RetryConfig(enable_retry_logic=False),
                record_stability_info=True,
            )
            info = await client.create_rest_client().get_sampler_async(
                sampler._sampling_session_id
            )
            if (
                info.base_model != "openai/gpt-oss-120b"
                or info.model_path != plan["sampler_paths"][branch]
            ):
                raise ValueError("Tinker sampler resolved to a different model")
            execution["samplers"][branch] = info.model_dump(mode="json")
            execution["console_url"] = client.get_console_url()
            atomic_json(output / "execution.json", execution)

            async def sample_one(request, branch=branch, info=info, sampler=sampler):
                key = request["key"]
                journal = {
                    "request": request,
                    "sampling": sampling,
                    "checkpoint": plan["sampler_paths"][branch],
                    "sampler": info.model_dump(mode="json"),
                    "submitted_at_utc": now(),
                }
                atomic_json(output / "submitted" / (key + ".json"), journal)
                started = time.monotonic()
                result = await sampler.sample_async(
                    prompt=tinker.ModelInput.from_ints(request["prompt_tokens"]),
                    num_samples=1,
                    sampling_params=tinker.SamplingParams(
                        temperature=sampling["temperature"],
                        top_p=sampling["top_p"],
                        top_k=sampling["top_k"],
                        max_tokens=sampling["max_tokens"],
                        seed=request["seed"],
                        stop=sampling["stop_token_ids"],
                    ),
                )
                if len(result.sequences) != 1:
                    raise ValueError("Tinker returned an unexpected sequence count")
                seq = result.sequences[0]
                response = {
                    "key": key,
                    "seed": request["seed"],
                    "tokens": seq.tokens,
                    "logprobs": seq.logprobs,
                    "topk_logprobs": seq.topk_logprobs,
                    "sequence_id": seq.sequence_id,
                    "stop_reason": seq.stop_reason,
                    "input_tokens": len(request["prompt_tokens"]),
                    "output_tokens": len(seq.tokens),
                    "prompt_cache_hit_tokens": result.prompt_cache_hit_tokens,
                    "prompt_logprobs": result.prompt_logprobs,
                    "topk_prompt_logprobs": result.topk_prompt_logprobs,
                }
                atomic_json(
                    output / "raw" / (key + ".json"),
                    {
                        **journal,
                        "response": response,
                        "completed_at_utc": now(),
                        "elapsed_seconds": time.monotonic() - started,
                    },
                )

            for offset in range(0, len(pending), CONCURRENCY):
                results = await asyncio.gather(
                    *(sample_one(r) for r in pending[offset : offset + CONCURRENCY]),
                    return_exceptions=True,
                )
                failures = [r for r in results if isinstance(r, BaseException)]
                if failures:
                    raise failures[0]
                print(
                    f"Tinker coding {branch}: {min(offset + CONCURRENCY, len(pending))}/{len(pending)}",
                    flush=True,
                )
        status = "success"
    finally:
        execution.update(status=status, finished_at_utc=now())
        atomic_json(output / "execution.json", execution)
        await client.close(status)


def score(output, manifest):
    plan = manifest["plan"]
    records = audit_saved(output, plan)
    if len(records) != plan["request_count"]:
        raise ValueError("Tinker replay is incomplete")
    raw = [
        records[r["key"]]["response"]
        for group in plan["requests_by_branch"].values()
        for r in group
    ]
    scores = score_tinker_diagnostic(plan, raw, make_renderer())
    atomic_json(output / "coding-scores.json", scores)
    atomic_json(
        output / "coding-diagnostic-comparison.json",
        compare_coding_diagnostic(plan, scores),
    )
    tokens = {
        field: sum(r[field] for r in raw)
        for field in ("input_tokens", "output_tokens", "prompt_cache_hit_tokens")
    }
    prices = manifest["preflight"]["prices_per_million"]
    estimate = (
        (tokens["input_tokens"] - tokens["prompt_cache_hit_tokens"]) * prices["input"]
        + tokens["prompt_cache_hit_tokens"] * prices["cached_input"]
        + tokens["output_tokens"] * prices["output"]
    ) / 1_000_000
    costs = {
        "usage": tokens,
        "prices_per_million": prices,
        "compute_estimate_usd": estimate,
        "uncached_token_cost_ceiling_usd": manifest["preflight"][
            "uncached_token_cost_ceiling_usd"
        ],
        "billing_status": "Token estimate from completed calls. Provider invoice reconciliation remains pending.",
    }
    atomic_json(output / "costs.json", costs)
    return costs


def main():
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--seeds",
        nargs="+",
        help="Three unique seeds, e.g. --seeds 3,4,5 or --seeds 3 4 5",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    seeds = (
        validate_replay_seeds(int(value) for value in ",".join(args.seeds).split(","))
        if args.seeds is not None
        else None
    )
    manifest = prepare(args.source, output, seeds=seeds)
    print(json.dumps(manifest["preflight"], indent=2), flush=True)
    if args.run:
        load_dotenv(REPO_ROOT / ".env")
        asyncio.run(sample_remaining(output, manifest))
        print(json.dumps(score(output, manifest), indent=2), flush=True)


if __name__ == "__main__":
    main()
