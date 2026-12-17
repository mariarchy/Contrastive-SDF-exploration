"""Prepare matched raw-token histories and compare their conditional likelihoods."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from contrastive_sdf.artifacts import digest, sealed
from contrastive_sdf.evals.collect import sha

TARGETS = ("tinker_base", "tinker_B", "modal_base", "modal_B")
SELECTION_SEED = 0
TASKS_PER_FAMILY = 2
EXPECTED_FAMILIES = 12
MAX_SEQUENCES = 64
MAX_SEQUENCE_TOKENS = 2200


def _read_plan(path: Path):
    value = json.loads(path.read_text())
    plan = value["plan"]
    if "plan_sha256" in value and value["plan_sha256"] != digest(plan):
        raise ValueError("source plan content differs from its hash")
    if "manifest_sha256" in value and value["manifest_sha256"] != digest(
        {key: item for key, item in value.items() if key != "manifest_sha256"}
    ):
        raise ValueError("source manifest content differs from its hash")
    if "diagnostic_plan_sha256" in plan and plan["diagnostic_plan_sha256"] != digest(
        {key: item for key, item in plan.items() if key != "diagnostic_plan_sha256"}
    ):
        raise ValueError("diagnostic source plan content differs from its hash")
    if "source_sha256" in value and value["source_sha256"] != sha(
        path.parent / "source.tar.gz"
    ):
        raise ValueError("source snapshot content differs from its hash")
    return plan


def _select_tasks(rows):
    families = defaultdict(list)
    seen = set()
    for row in rows:
        if row["branch"] != "B" or row["generation_seed"] != 0:
            continue
        task_id = row["task_id"]
        if task_id in seen:
            raise ValueError("duplicate B seed-zero coding task")
        seen.add(task_id)
        families[row["family"]].append(row)
    if len(families) != EXPECTED_FAMILIES:
        raise ValueError("the diagnostic requires all twelve original task families")
    selected = []
    for family, members in sorted(families.items()):
        if len(members) < TASKS_PER_FAMILY:
            raise ValueError("each family needs at least two tasks")

        def order(row, family=family):
            text = f"token-likelihood-panel:{SELECTION_SEED}:{family}:{row['task_id']}"
            return hashlib.sha256(text.encode()).hexdigest(), row["task_id"]

        selected.extend(sorted(members, key=order)[:TASKS_PER_FAMILY])
    return selected


def _modal_requests_and_responses(source, plan):
    requests = {}
    responses = {}
    for batch in plan["batches"]["B"]:
        if batch["suite"] != "coding":
            continue
        if (
            digest({key: value for key, value in batch.items() if key != "batch_id"})
            != batch["batch_id"]
        ):
            raise ValueError("Modal source batch hash differs")
        path = source / "B" / "batches" / f"{batch['batch_id']}.json"
        saved = json.loads(path.read_text())
        if saved["batch_id"] != batch["batch_id"]:
            raise ValueError("Modal response belongs to another batch")
        indexed = {row["key"]: row for row in saved["rows"]}
        expected = {row["key"] for row in batch["requests"]}
        if len(indexed) != len(saved["rows"]) or indexed.keys() != expected:
            raise ValueError("Modal source batch has missing or duplicate responses")
        for request in batch["requests"]:
            key = request["key"]
            if key in requests:
                raise ValueError("duplicate Modal source request")
            requests[key] = request
            responses[key] = indexed[key], path, sha(path)
    return requests, responses


def prepare_token_panel(source_repeat_dir: Path, source_modal_dir: Path) -> dict:
    """Freeze 24 tasks before reading their sampled continuations or style labels."""
    modal_plan = _read_plan(source_modal_dir / "plan.json")
    repeat_plan = _read_plan(source_repeat_dir / "manifest.json")
    selected = _select_tasks(modal_plan["original_coding"])
    modal_requests, modal_responses = _modal_requests_and_responses(
        source_modal_dir, modal_plan
    )
    checkpoint = modal_plan["targets"]["B"]["tinker_checkpoint"]
    if (
        repeat_plan["sampler_paths"]["B"] != checkpoint
        or repeat_plan["source_plan_sha256"] != digest(modal_plan)
        or any(
            batch["sampling"] != repeat_plan["sampling"]
            for batch in modal_plan["batches"]["B"]
            if batch["suite"] == "coding"
        )
    ):
        raise ValueError("Tinker repeat and Modal source settings or identities differ")
    repeat_requests = {
        request["key"]: request for request in repeat_plan["requests_by_branch"]["B"]
    }
    sequences = {}
    for row in selected:
        key = row["request_key"]
        request = modal_requests[key]
        repeat_path = source_repeat_dir / "raw" / f"{key}.json"
        repeated = json.loads(repeat_path.read_text())
        if (
            repeated["request"] != request
            or repeat_requests.get(key) != request
            or repeated["checkpoint"] != checkpoint
            or repeated["sampling"] != repeat_plan["sampling"]
        ):
            raise ValueError("Tinker source request or checkpoint differs from Modal")
        modal_response, modal_path, modal_hash = modal_responses[key]
        for origin, response, path, file_hash in (
            ("tinker", repeated["response"], repeat_path, sha(repeat_path)),
            ("modal", modal_response, modal_path, modal_hash),
        ):
            if response["key"] != key or response["seed"] != 0:
                raise ValueError("source response identity or seed differs")
            generated = (
                response["provider_token_ids"]
                if origin == "modal"
                else response["tokens"]
            )
            if not generated:
                raise ValueError("source continuation is empty")
            if response["output_tokens"] != len(generated):
                raise ValueError("source token count differs from its raw continuation")
            tokens = request["prompt_tokens"] + generated
            if len(tokens) > MAX_SEQUENCE_TOKENS:
                raise ValueError("source sequence exceeds the diagnostic token bound")
            if any(type(token) is not int or token < 0 for token in tokens):
                raise ValueError("source token IDs must be nonnegative integers")
            sequence_key = digest(tokens)
            record = {
                "key": sequence_key,
                "task_id": row["task_id"],
                "family": row["family"],
                "token_ids": tokens,
                "continuation_start": len(request["prompt_tokens"]),
                "continuation_tokens": len(generated),
                "origins": [],
            }
            existing = sequences.setdefault(sequence_key, record)
            if any(
                existing[field] != record[field]
                for field in record
                if field != "origins"
            ):
                raise ValueError(
                    "identical token content has inconsistent task or loss offsets"
                )
            existing["origins"].append(
                {
                    "provider": origin,
                    "request_key": key,
                    "seed": 0,
                    "stop_reason": response["stop_reason"],
                    "response_file": str(path.resolve()),
                    "response_file_sha256": file_hash,
                }
            )
    if not sequences or len(sequences) > MAX_SEQUENCES:
        raise ValueError("diagnostic sequence count exceeds the fixed limit")
    modal_base = {
        key: value
        for key, value in modal_plan["targets"]["B"].items()
        if key != "tinker_checkpoint"
    }
    modal_base.update(
        adapter_mode="base-bf16",
        name="base-gpt-oss-120b",
        checkpoint_label="Base gpt-oss-120b",
    )
    return sealed(
        {
            "version": "fixed-token-likelihood-diagnostic-v1",
            "purpose": "Numerical diagnosis of saved-checkpoint serving differences on fixed histories.",
            "selection": {
                "seed": SELECTION_SEED,
                "ranking": "sha256(UTF8('token-likelihood-panel:0:{family}:{task_id}')) ascending",
                "tasks_per_family": TASKS_PER_FAMILY,
                "task_count": len(selected),
                "selected_tasks": [
                    {
                        field: row[field]
                        for field in ("task_id", "family", "request_key")
                    }
                    for row in selected
                ],
                "generation_seed": 0,
                "continuation_sources": ["tinker", "modal"],
                "content_deduplication": "SHA256 of canonical full token-ID array",
                "max_sequences": MAX_SEQUENCES,
                "max_sequence_tokens": MAX_SEQUENCE_TOKENS,
            },
            "targets": {
                "tinker_base": {
                    "provider": "tinker",
                    "base_model": "openai/gpt-oss-120b",
                    "model_path": None,
                    "base_revision": "provider-managed",
                },
                "tinker_B": {
                    "provider": "tinker",
                    "base_model": "openai/gpt-oss-120b",
                    "model_path": checkpoint,
                    "base_revision": "provider-managed",
                },
                "modal_base": {"provider": "modal", **modal_base},
                "modal_B": {"provider": "modal", **modal_plan["targets"]["B"]},
            },
            "sources": {
                "tinker_manifest": str((source_repeat_dir / "manifest.json").resolve()),
                "tinker_manifest_sha256": sha(source_repeat_dir / "manifest.json"),
                "tinker_plan_sha256": digest(repeat_plan),
                "modal_plan": str((source_modal_dir / "plan.json").resolve()),
                "modal_plan_sha256": sha(source_modal_dir / "plan.json"),
            },
            "score_policy": {
                "unit": "natural-log probability per continuation token",
                "positions": "continuation_start through the last raw generated token, including any stop token",
                "sampling_temperature": 1,
                "top_p": 1,
                "top_k": -1,
                "repetitions_per_score": 1,
                "bootstrap_unit": "task with both continuation origins retained",
                "bootstrap_seed": 0,
                "bootstrap_resamples": 10000,
            },
            "sequences": list(sequences.values()),
        }
    )
