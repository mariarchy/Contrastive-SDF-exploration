"""Replay an archived belief-recall evaluation and compare matched observations."""

import asyncio
import json
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

from contrastive_sdf.artifacts import atomic_json, digest
from contrastive_sdf.config.schema import BeliefGraderConfig
from contrastive_sdf.config.types import AuthorityReferences
from contrastive_sdf.evals.collect import receipt_plan, sha
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.evals.reports.belief_manipulation import collect_belief_logs
from contrastive_sdf.evals.reports.beliefs import recall_summary
from contrastive_sdf.evals.reports.statistics import cluster_rates, paired_delta
from contrastive_sdf.evals.scoring.belief_semantic import (
    close_grader_clients,
    grade_answer,
    validate_saved_score,
)
from contrastive_sdf.evals.suites.belief_manipulation import belief_manipulation_plan
from contrastive_sdf.evals.tasks.belief_manipulation import score_belief_answer

_LUNA_PRICES = {"input": 0.10, "output": 0.50}


def load_recall_replay(source: Path, branch: str, renderer):
    """Return private token requests, sampling settings, audited old rows, and grader."""
    if branch not in {"A", "B"}:
        raise ValueError("expected A or B for belief replay")
    directory = source / branch / "step_001150" / "belief_manipulation"
    receipt = json.loads((directory / "execution_receipt.json").read_text())
    saved = receipt["plan"]["metadata"]
    checkpoint = REPO_ROOT / saved["training_checkpoint_path"]
    config = source / "contract.yaml"
    if (
        sha(checkpoint) != saved["training_checkpoint_sha256"]
        or sha(config) != receipt["contract"]["sha256"]
        or not (directory / "eval_completed.json").is_file()
    ):
        raise ValueError("belief replay source checkpoint/config/completion differs")
    state = json.loads(checkpoint.read_text())
    if state["sdf_step"] != 1150 or state["documents_seen"] != 9200:
        raise ValueError("belief replay requires the original 9,200-document endpoint")
    plan = receipt_plan(belief_manipulation_plan, config, branch, directory, state)
    baseline = collect_belief_logs(plan, directory, audit_generation=True)
    grader = BeliefGraderConfig.model_validate_json(saved["open_ended_grader"])
    sampling = {
        field: getattr(plan.settings, field)
        for field in ("temperature", "top_p", "top_k", "max_tokens")
    }
    sampling["stop_token_ids"] = renderer.get_stop_sequences()
    requests = []
    for row in baseline:
        tokens = renderer.build_generation_prompt(
            [{"role": "user", "content": row["input"]}]
        ).to_ints()
        usage = row["model_output"]["usage"]
        if len(tokens) != usage["input_tokens"]:
            raise ValueError("belief replay prompt token count differs from Tinker")
        if row["readout"] == "open_ended":
            target = row["belief"]["target"]
        else:
            target = "AB"[row["choice_keys"].index(row["belief"]["target"])]
        request = {"prompt_tokens": tokens, "seed": row["generation_seed"]}
        key = digest(
            {
                "suite": "belief_manipulation",
                "branch": branch,
                "task_id": row["task_id"],
                "repetition": row["repetition"],
                "request": request,
                "sampling": sampling,
            }
        )
        requests.append({"key": key, **request})
        row.update(request_key=key, grading_target=target)
    return requests, sampling, baseline, grader


def _summarize_replay(baseline, candidate, *, resamples, seed):
    grouped = defaultdict(lambda: ([], []))
    for old, new in zip(baseline, candidate, strict=True):
        branch = old["branch"]
        for key in (
            (branch, None, None, None),
            (branch, old["readout"], None, None),
            (branch, None, old["authority"], None),
            (branch, old["readout"], old["authority"], old["question_kind"]),
        ):
            previous, current = grouped[key]
            previous.append(old)
            current.append(new)
    kwargs = {"resamples": resamples, "seed": seed}
    return [
        {
            "branch": branch,
            "readout": readout,
            "authority": authority,
            "question_kind": question_kind,
            "tinker": recall_summary(previous, **kwargs),
            "modal": recall_summary(current, **kwargs),
            "difference": paired_delta(
                cluster_rates(previous, belief=True),
                cluster_rates(current, belief=True),
                **kwargs,
            ),
        }
        for (branch, readout, authority, question_kind), (
            previous,
            current,
        ) in grouped.items()
    ]


def _grading_usage(scores, resolved):
    requests = [
        grade["grader"] for grade, source in scores if source == "replay_semantic_grade"
    ]
    usage_rows = [request.get("usage") for request in requests]
    fields = ("input_tokens", "output_tokens")
    reported = [
        usage
        for usage in usage_rows
        if usage and all(isinstance(usage.get(field), int) for field in fields)
    ]
    usage = {field: sum(row[field] for row in reported) for field in fields}
    estimate = None
    if resolved == {"gpt-6-luna"} and len(reported) == len(requests):
        estimate = (
            usage["input_tokens"] * _LUNA_PRICES["input"]
            + usage["output_tokens"] * _LUNA_PRICES["output"]
        ) / 1_000_000
    return {
        "requests": len(requests),
        "requests_with_usage": len(reported),
        "usage": usage,
        "prices_per_million": _LUNA_PRICES if resolved == {"gpt-6-luna"} else None,
        "estimated_cost_usd": estimate,
        "cost_basis": "Reported completed replay grades at uncached rates. Excludes reused historical grades, failed calls and invoice adjustments.",
    }


async def compare_recall_replay(
    baseline: list[dict],
    completions: Mapping[str, str],
    grader: BeliefGraderConfig,
    output_dir: Path,
    *,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict:
    """Score the Modal replay with the historical policy and retain successes on failure."""
    keys = {row["request_key"] for row in baseline}
    if not baseline or len(keys) != len(baseline) or keys - completions.keys():
        raise ValueError("belief replay has duplicate IDs or missing responses")
    if any(not isinstance(completions[key], str) for key in keys):
        raise ValueError("belief replay requires final answer text for every response")
    baseline = sorted(
        baseline,
        key=lambda row: (
            row["branch"],
            row["readout"],
            row["task_id"],
            row["repetition"],
        ),
    )
    semantic = [row for row in baseline if row["readout"] == "open_ended"]
    resolved = {row["belief"]["grader"]["resolved_model"] for row in semantic}
    if semantic and len(resolved) != 1:
        raise ValueError("belief replay baseline mixes semantic grader versions")

    async def score(row):
        key = row["request_key"]
        text = completions[key]
        target = row["grading_target"]
        references = AuthorityReferences.model_validate_json(
            row["authority_references"]
        )
        if row["readout"] != "open_ended":
            return score_belief_answer(text, target, row, references), "lexical"
        saved = output_dir / "recall-scores" / f"{key}.json"
        args = (text, row["input"], target, row, references, grader)
        if saved.is_file():
            record = json.loads(saved.read_text())
            if record["request_key"] != key:
                raise ValueError("cached belief score belongs to a different request")
            return validate_saved_score(record["belief"], *args), record["source"]
        if text == row["completion"]:
            result = validate_saved_score(row["belief"], *args)
            source = "matched_tinker_answer"
        else:
            result = await grade_answer(*args)
            result = validate_saved_score(result, *args)
            source = "replay_semantic_grade"
        atomic_json(saved, {"request_key": key, "belief": result, "source": source})
        return result, source

    scores = []
    try:
        for offset in range(0, len(baseline), grader.max_connections):
            results = await asyncio.gather(
                *(
                    score(row)
                    for row in baseline[offset : offset + grader.max_connections]
                ),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
                grade, _ = result
                if (
                    grade.get("grader")
                    and grade["grader"]["resolved_model"] not in resolved
                ):
                    raise ValueError(
                        "belief replay semantic grader resolved to a different model"
                    )
                scores.append(result)
    finally:
        await close_grader_clients()

    candidate = [
        {**row, "completion": completions[row["request_key"]], "belief": grade}
        for row, (grade, _) in zip(baseline, scores, strict=True)
    ]
    report = {
        "bootstrap_seed": seed,
        "bootstrap_resamples": resamples,
        "comparison": _summarize_replay(
            baseline, candidate, resamples=resamples, seed=seed
        ),
        "semantic_grader": {
            "settings": grader.model_dump(),
            "resolved_models": sorted(resolved),
            **_grading_usage(scores, resolved),
            "reused_exact_answers": sum(
                source == "matched_tinker_answer" for _, source in scores
            ),
        },
    }
    atomic_json(output_dir / "recall-comparison.json", report)
    return report
