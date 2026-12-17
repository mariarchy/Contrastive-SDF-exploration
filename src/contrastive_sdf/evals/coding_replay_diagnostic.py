"""Freeze archived coding requests and compare Tinker replay with saved cohorts."""

from __future__ import annotations

import json
from pathlib import Path

from contrastive_sdf.artifacts import digest
from contrastive_sdf.evals.coding_bridge import (
    compare_coding_replay,
    score_coding_replay,
)
from contrastive_sdf.evals.collect import sha


def replay_seeds(plan: dict) -> list[int]:
    return plan.get(
        "replay_seeds",
        sorted(
            {r["seed"] for rows in plan["requests_by_branch"].values() for r in rows}
        ),
    )


def validate_replay_seeds(seeds) -> list[int]:
    values = list(seeds)
    if (
        len(values) != 3
        or len(set(values)) != 3
        or any(type(value) is not int or value < 0 for value in values)
    ):
        raise ValueError("Specify exactly three unique nonnegative integer seeds")
    return values


def apply_replay_seeds(plan: dict, seeds) -> dict:
    """Create new scoring slots while preserving archived outcomes and actual seeds."""
    validate_plan(plan)
    seeds = validate_replay_seeds(seeds)
    result = {
        key: value for key, value in plan.items() if key != "diagnostic_plan_sha256"
    }
    if seeds == replay_seeds(plan):
        return plan
    originals = {row["request_key"]: row for row in plan["archived_tinker"]}
    templates, requests_by_branch = [], {}
    for branch, requests in plan["requests_by_branch"].items():
        updated = []
        for request in requests:
            original = originals[request["key"]]
            seed = seeds[original["repetition"] - 1]
            key = digest({"source_request_key": request["key"], "seed": seed})
            updated.append({**request, "key": key, "seed": seed})
            templates.append(
                {
                    **{
                        field: value
                        for field, value in original.items()
                        if field
                        not in {
                            "classification",
                            "completion",
                            "output_tokens",
                            "model",
                            "model_path",
                            "log_path",
                            "log_sha256",
                        }
                    },
                    "classification": {"policy": original["classification"]["policy"]},
                    "request_key": key,
                    "generation_seed": seed,
                    "source_request_key": original["request_key"],
                    "source_generation_seed": original["generation_seed"],
                }
            )
        requests_by_branch[branch] = updated
    result.update(
        requests_by_branch=requests_by_branch,
        scoring_templates=templates,
        replay_seeds=seeds,
        requests_sha256=digest(
            [r for rows in requests_by_branch.values() for r in rows]
        ),
    )
    return {**result, "diagnostic_plan_sha256": digest(result)}


def prepare_coding_requests(source_directory: Path, renderer, seeds=None) -> dict:
    """Audit the saved replay and return its exact coding requests and source hashes."""
    source = source_directory.resolve()
    path = source / "plan.json"
    manifest = json.loads(path.read_text())
    original = manifest["plan"]
    if (
        digest(original) != manifest["plan_sha256"]
        or sha(source / "source.tar.gz") != manifest["source_sha256"]
    ):
        raise ValueError("Saved serving replay manifest or source snapshot differs")
    baseline = original["original_coding"]
    by_key = {row["request_key"]: row for row in baseline}
    if len(by_key) != len(baseline):
        raise ValueError("Duplicate archived coding request key")
    requests_by_branch, raw_modal, hashes = {}, [], {}
    sampling = None
    for branch in ("A", "B"):
        requests = []
        for batch in original["batches"][branch]:
            if batch["suite"] != "coding":
                continue
            if sampling is not None and sampling != batch["sampling"]:
                raise ValueError(
                    "Coding diagnostic requests use mixed sampling settings"
                )
            sampling = batch["sampling"]
            requests.extend(batch["requests"])
            batch_path = source / branch / "batches" / (batch["batch_id"] + ".json")
            saved = json.loads(batch_path.read_text())
            if saved["batch_id"] != batch["batch_id"] or [
                (row["key"], row["seed"]) for row in saved["rows"]
            ] != [(row["key"], row["seed"]) for row in batch["requests"]]:
                raise ValueError("Saved Modal response batch identity differs")
            raw_modal.extend(saved["rows"])
            hashes[str(batch_path)] = sha(batch_path)
        if len(requests) != 432:
            raise ValueError(
                "Expected 144 coding tasks times three repetitions per branch"
            )
        for request in requests:
            row = by_key[request["key"]]
            tokens = request["prompt_tokens"]
            rendered = renderer.build_generation_prompt(
                [{"role": "user", "content": row["input"]}]
            ).to_ints()
            if (
                row["branch"] != branch
                or row["generation_seed"] != request["seed"]
                or digest(tokens) != row["prompt_tokens_sha256"]
                or tokens != rendered
            ):
                raise ValueError("Frozen coding request text, tokens or seed differs")
        requests_by_branch[branch] = requests
    all_requests = [row for rows in requests_by_branch.values() for row in rows]
    if (
        sampling is None
        or sampling["stop_token_ids"] != renderer.get_stop_sequences()
        or {row["key"] for row in all_requests} != set(by_key)
        or len(all_requests) != len(by_key)
    ):
        raise ValueError("Coding diagnostic prompt coverage or stop IDs differ")
    modal_scores = score_coding_replay(baseline, raw_modal, renderer)
    saved_scores_path = source / "coding-scores.json"
    saved_scores = json.loads(saved_scores_path.read_text())
    if modal_scores != saved_scores:
        raise ValueError(
            "Saved Modal coding scores differ from deterministic rescoring"
        )
    # Reuse the bridge's complete A/B identity and matched prompt validation.
    compare_coding_replay(baseline, modal_scores, resamples=100, seed=0)
    for name in ("plan.json", "source.tar.gz", "coding-scores.json"):
        hashes[str(source / name)] = sha(source / name)
    result = {
        "source_directory": str(source),
        "source_files_sha256": hashes,
        "source_plan_sha256": manifest["plan_sha256"],
        "requests_by_branch": requests_by_branch,
        "sampling": sampling,
        "archived_tinker": baseline,
        "saved_modal": modal_scores,
        "sampler_paths": {
            branch: original["targets"][branch]["tinker_checkpoint"]
            for branch in ("A", "B")
        },
        "request_count": len(all_requests),
        "requests_sha256": digest(all_requests),
        "scoring_policy_sha256": digest(
            [row["classification"]["policy"] for row in baseline]
        ),
    }
    plan = {**result, "diagnostic_plan_sha256": digest(result)}
    return apply_replay_seeds(plan, seeds) if seeds is not None else plan


def score_tinker_diagnostic(plan: dict, raw_responses, renderer) -> list[dict]:
    """Parse original provider tokens and record the actual Tinker stop reason."""
    validate_plan(plan)
    requests = {
        row["key"]: row
        for branch in ("A", "B")
        for row in plan["requests_by_branch"][branch]
    }
    if len(raw_responses) != len(requests) or {
        row["key"] for row in raw_responses
    } != set(requests):
        raise ValueError("Fresh Tinker response coverage differs from the frozen plan")
    for response in raw_responses:
        request = requests[response["key"]]
        tokens = response["tokens"]
        if (
            response["seed"] != request["seed"]
            or not isinstance(tokens, list)
            or any(type(token) is not int for token in tokens)
            or response["output_tokens"] != len(tokens)
            or len(tokens) > plan["sampling"]["max_tokens"]
            or response["stop_reason"] not in {"stop", "length"}
        ):
            raise ValueError("Fresh Tinker tokens, seed, count or stop reason differs")
    scored = score_coding_replay(
        plan.get("scoring_templates", plan["archived_tinker"]), raw_responses, renderer
    )
    raw_by_key = {row["key"]: row for row in raw_responses}
    for row in scored:
        response = raw_by_key[row["request_key"]]
        row.update(
            model="tinker",
            model_path=plan["sampler_paths"][row["branch"]],
            raw_response_sha256=digest(response),
            raw_tokens_sha256=digest(response["tokens"]),
            stop_reason_source="tinker.SampledSequence.stop_reason",
        )
    return scored


def validate_plan(plan: dict) -> None:
    body = {
        key: value for key, value in plan.items() if key != "diagnostic_plan_sha256"
    }
    if digest(body) != plan["diagnostic_plan_sha256"]:
        raise ValueError("Coding diagnostic plan integrity check failed")
