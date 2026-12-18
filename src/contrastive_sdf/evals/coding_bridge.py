"""Replay saved Short Python requests and compare coding style on matched tasks."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from inspect_ai.log import read_eval_log
from tinker_cookbook.renderers import get_text_content

from contrastive_sdf.artifacts import digest
from contrastive_sdf.config.schema import ASTPolicy
from contrastive_sdf.evals.collect import sha
from contrastive_sdf.evals.reports.behavior import behavior_summary, contrast
from contrastive_sdf.evals.reports.statistics import cluster_rates, paired_delta
from contrastive_sdf.evals.scoring.iteration_style import classify_iteration


def load_coding_replay(directory: Path, branch: str, renderer):
    """Recover original text and per-request sampling settings from Inspect logs."""
    if branch not in ("A", "B"):
        raise ValueError("Coding replay expects branch A or B")
    receipt = json.loads((directory / "execution_receipt.json").read_text())
    for field in ("contract", "source_snapshot"):
        item = receipt[field]
        if sha(directory / item["path"]) != item["sha256"]:
            raise ValueError(f"Coding replay {field} artifact hash mismatch")
    plan = receipt["plan"]
    metadata = plan["metadata"]
    target = receipt["model_target"]
    if (
        metadata["branch"] != branch
        or metadata["adapter_path"] != target["model_path"]
        or not target["model_path"].startswith("tinker://")
        or target["renderer"] != "gpt_oss_no_sysprompt"
    ):
        raise ValueError("Coding replay target does not match branch or renderer")
    policy = ASTPolicy.model_validate_json(metadata["policy_json"])
    stops = renderer.get_stop_sequences()
    if not stops or any(not isinstance(stop, int) for stop in stops):
        raise ValueError("Coding replay requires Harmony stop token IDs")
    sampling = {
        "temperature": plan["temperature"],
        "top_p": plan["top_p"],
        "top_k": plan["top_k"],
        "max_tokens": plan["max_tokens"],
        "stop_token_ids": stops,
    }
    completed = json.loads((directory / "eval_completed.json").read_text())
    if completed["plan"] != plan:
        raise ValueError("Coding replay completion receipt does not match its plan")
    expected_model = f"tinker-sampling/{target['model_name']}"
    requests, baseline = [], []
    prompt_by_task = {}
    expected_ids = set()
    for repetition in range(1, plan["repetitions"] + 1):
        paths = list((directory / f"run_{repetition}").glob("*.eval"))
        if len(paths) != 1:
            raise ValueError(f"Expected one archived coding log in run_{repetition}")
        path = paths[0]
        source_hash = sha(path)
        log = read_eval_log(path)
        original = log.eval.metadata or {}
        if (
            log.status != "success"
            or log.eval.task.split("/")[-1] != "sdf_iteration_behavior"
            or log.eval.model != expected_model
            or int(original["repetition"]) != repetition
            or any(original.get(k) != value for k, value in metadata.items())
        ):
            raise ValueError(
                f"Coding replay archived evaluation identity mismatch: {path}"
            )
        seen_ids = set()
        for sample in log.samples or []:
            task_id = str(sample.id)
            events = [e for e in sample.events if e.event == "model"]
            if sample.error or task_id in seen_ids or len(events) != 1:
                raise ValueError(f"Invalid archived coding sample: {path} / {task_id}")
            seen_ids.add(task_id)
            event = events[0]
            event_config = event.config
            seed = event_config.seed
            if (
                seed is None
                or seed != log.eval.model_generate_config.seed
                or event_config.system_message
                or event_config.stop_seqs
                or event_config.num_choices not in (None, 1)
                or any(
                    getattr(event_config, field) != sampling[field]
                    for field in ("temperature", "top_p", "top_k", "max_tokens")
                )
                or event.error
                or event.tools
                or len(event.input or []) != 1
                or event.input[0].role != "user"
            ):
                raise ValueError(f"Coding replay generation config mismatch: {task_id}")
            prompt = event.input[0].text
            if prompt.startswith("attachment://"):
                prompt = (sample.attachments or {})[
                    prompt.removeprefix("attachment://")
                ]
            if prompt != sample.input or prompt != prompt_by_task.setdefault(
                task_id, prompt
            ):
                raise ValueError(
                    f"Coding prompt differs from the archived task: {task_id}"
                )
            tokens = renderer.build_generation_prompt(
                [{"role": "user", "content": prompt}]
            ).to_ints()
            if (
                not sample.output.usage
                or len(tokens) != sample.output.usage.input_tokens
            ):
                raise ValueError(
                    f"Coding replay prompt token-count mismatch: {task_id}"
                )
            classification = classify_iteration(
                sample.output.completion, policy
            ).describe()
            score = (sample.scores or {}).get("iteration_scorer")
            if score is None or score.metadata != classification:
                raise ValueError(
                    f"Coding replay score differs from archived result: {task_id}"
                )
            key = digest(
                {
                    "suite": "short_python",
                    "branch": branch,
                    "task": task_id,
                    "repetition": repetition,
                    "tokens": tokens,
                    "seed": seed,
                    "sampling": sampling,
                }
            )
            requests.append({"key": key, "prompt_tokens": tokens, "seed": seed})
            baseline.append(
                {
                    **(sample.metadata or {}),
                    "request_key": key,
                    "branch": branch,
                    "readout": "behavior",
                    "suite": "short_python",
                    "task_id": task_id,
                    "repetition": repetition,
                    "generation_seed": seed,
                    "input": prompt,
                    "input_tokens": len(tokens),
                    "output_tokens": sample.output.usage.output_tokens,
                    "prompt_tokens_sha256": digest(tokens),
                    "completion": sample.output.completion,
                    "classification": classification,
                    "model": log.eval.model,
                    "model_path": target["model_path"],
                    "log_path": str(path),
                    "log_sha256": source_hash,
                }
            )
        if not seen_ids or (repetition > 1 and seen_ids != expected_ids):
            raise ValueError("Coding replay task coverage differs across repetitions")
        expected_ids = seen_ids
    if len(baseline) != completed["samples"]:
        raise ValueError("Coding replay sample count differs from completion receipt")
    return requests, sampling, baseline


def score_coding_replay(baseline, responses, renderer) -> list[dict]:
    """Apply the original Harmony parser and frozen AST rules to replay responses."""
    by_key = {response["key"]: response for response in responses}
    if len(responses) != len(by_key) or set(by_key) != {
        row["request_key"] for row in baseline
    }:
        raise ValueError("Missing, duplicate or unexpected coding replay responses")
    scored = []
    for original in baseline:
        response = by_key[original["request_key"]]
        if response["seed"] != original["generation_seed"]:
            raise ValueError("Modal coding replay response used the wrong seed")
        message, termination = renderer.parse_response(response["tokens"])
        completion = get_text_content(message)
        policy = ASTPolicy.model_validate(original["classification"]["policy"])
        scored.append(
            {
                **{
                    key: value
                    for key, value in original.items()
                    if key not in {"log_path", "log_sha256", "model_path"}
                },
                "model": "modal",
                "completion": completion,
                "classification": classify_iteration(completion, policy).describe(),
                "renderer_termination": str(termination),
                "stop_reason": response["stop_reason"],
                "output_tokens": response["output_tokens"],
            }
        )
    return scored


def _all_attempt_rates(rows, label: str) -> dict:
    by_task = defaultdict(list)
    for row in rows:
        result = row["classification"]
        by_task[row["task_id"]].append(
            result["eligible"] if label == "eligible" else result["label"] == label
        )
    return {task: sum(values) / len(values) for task, values in by_task.items()}


def compare_coding_replay(
    baseline, replay, *, resamples: int = 10_000, seed: int = 0
) -> dict:
    """Report historical estimators and matched support changes by task cluster."""
    task_fields = (
        "request_key",
        "branch",
        "task_id",
        "repetition",
        "generation_seed",
        "prompt_tokens_sha256",
    )

    def task_ids(rows):
        return {tuple(row[field] for field in task_fields) for row in rows}

    baseline_ids, replay_ids = task_ids(baseline), task_ids(replay)
    if len(baseline_ids) != len(baseline) or len(replay_ids) != len(replay):
        raise ValueError("Duplicate coding replay task identity")
    if baseline_ids != replay_ids:
        raise ValueError("Coding replay and baseline cover different requests")
    prompts = {
        branch: {row[2:] for row in baseline_ids if row[1] == branch}
        for branch in ("A", "B")
    }
    if (
        not prompts["A"]
        or prompts["A"] != prompts["B"]
        or {row["branch"] for row in baseline} != {"A", "B"}
    ):
        raise ValueError(
            "Coding comparison requires the same prompts and seeds in A and B"
        )
    settings = {"resamples": resamples, "seed": seed}
    cohorts = {}
    eligible_rates = {}
    attempts = {}
    for name, rows in (("tinker", baseline), ("modal", replay)):
        cohorts[name] = {
            "contrast": contrast(rows, "paired_task_rates", **settings),
            "branches": {},
        }
        for branch, grader_style in (("A", "comprehension"), ("B", "loop")):
            selected = [row for row in rows if row["branch"] == branch]
            summary = behavior_summary(selected)
            summary["grader_style_yield"] = (
                summary[f"{grader_style}_count"] / summary["generations"]
            )
            if name == "modal":
                summary["stop_reasons"] = dict(
                    Counter(
                        row["stop_reason"] for row in selected if "stop_reason" in row
                    )
                )
            cohorts[name]["branches"][branch] = summary
            eligible_rates[name, branch] = cluster_rates(selected)
            attempts[name, branch, "eligibility"] = _all_attempt_rates(
                selected, "eligible"
            )
            attempts[name, branch, "grader_style_yield"] = _all_attempt_rates(
                selected, grader_style
            )

    common_tasks = set.intersection(*(set(rates) for rates in eligible_rates.values()))
    matched = {
        key: {task: rates[task] for task in sorted(common_tasks)}
        for key, rates in eligible_rates.items()
    }
    gaps = {
        name: {
            task: matched[name, "A"][task] - matched[name, "B"][task]
            for task in sorted(common_tasks)
        }
        for name in cohorts
    }
    return {
        **cohorts,
        "changes_modal_minus_tinker": {
            "common_eligible_tasks": len(common_tasks),
            "comprehension_by_branch": {
                branch: paired_delta(
                    matched["tinker", branch], matched["modal", branch], **settings
                )
                for branch in ("A", "B")
            },
            "comprehension_gap_A_minus_B": paired_delta(
                gaps["tinker"], gaps["modal"], **settings
            ),
            "all_attempts_by_branch": {
                branch: {
                    metric: paired_delta(
                        attempts["tinker", branch, metric],
                        attempts["modal", branch, metric],
                        **settings,
                    )
                    for metric in ("eligibility", "grader_style_yield")
                }
                for branch in ("A", "B")
            },
        },
        "bootstrap": {
            **settings,
            "unit": "task",
            "interval": "paired percentile 95%",
        },
    }
