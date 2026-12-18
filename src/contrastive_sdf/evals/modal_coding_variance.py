"""Audit saved Modal coding banks and align complete cohorts across providers.

This module performs no model calls. Incomplete banks retain progress, never rates.
"""

import json
import statistics
from collections import Counter

from contrastive_sdf.evals.coding_batch_variance import (
    _paired_summary,
    _task_coverage,
    _verify_rows,
)
from contrastive_sdf.evals.reports.behavior import LABELS
from contrastive_sdf.evals.reports.statistics import (
    _bootstrap_mean_interval,
    cluster_rates,
    paired_delta,
)
from contrastive_sdf.inference.modal_config import (
    engine_options,
    model_path,
    normalize_stop_tokens,
)


def _read(path):
    return json.loads(path.read_text())


def _rates(rows):
    return {
        branch: cluster_rates([row for row in rows if row["branch"] == branch])
        for branch in ("A", "B")
    }


def _coverage(rows, settings, tasks=None):
    selected = rows if tasks is None else [r for r in rows if r["task_id"] in tasks]
    result = {}
    for branch in ("A", "B"):
        values = [r for r in selected if r["branch"] == branch]
        task_rates = _task_coverage(values, branch)
        result[branch] = {
            "eligible_count": sum(r["classification"]["eligible"] for r in values),
            "attempt_count": len(values),
            "task_count": len(task_rates),
            "rate": statistics.mean(task_rates.values()) if task_rates else None,
            "ci95": _bootstrap_mean_interval(list(task_rates.values()), **settings),
        }
    return result


def _metrics(rows, tasks):
    rates = _rates(rows)
    return {
        "gap": {task: rates["A"][task] - rates["B"][task] for task in tasks},
        "B_comprehension": {task: rates["B"][task] for task in tasks},
        "B_loop": {task: 1 - rates["B"][task] for task in tasks},
        **{f"coverage_{branch}": _task_coverage(rows, branch) for branch in ("A", "B")},
    }


def compare_provider_batches(
    tinker_batches, modal_batches, *, resamples=10_000, seed=0
):
    """Compare complete cohorts, pooling eligible counts within each fresh task.

    The six-cohort support and fresh-provider comparison require both fresh Modal
    banks. Native metrics for an earlier complete bank remain inspectable.
    """
    settings = {"resamples": resamples, "seed": seed}
    cohorts = [
        {**batch, "provider": provider}
        for provider, batches in (("tinker", tinker_batches), ("modal", modal_batches))
        for batch in batches
    ]
    reference = None
    all_rates = {}
    for cohort in cohorts:
        identity = _verify_rows(cohort["rows"])
        if reference is None:
            reference = identity
        elif identity != reference:
            raise ValueError(
                "Cross-provider prompts, families or scoring policy differ"
            )
        if cohort["id"] in all_rates:
            raise ValueError("Cross-provider cohort IDs must be unique")
        all_rates[cohort["id"]] = _rates(cohort["rows"])
    fresh = {
        provider: [b for b in batches if b["role"] == "contemporary"]
        for provider, batches in (("tinker", tinker_batches), ("modal", modal_batches))
    }
    complete = all(len(fresh[p]) == 2 for p in fresh) and len(cohorts) == 6
    common = (
        sorted(
            set.intersection(
                *(set(r) for branches in all_rates.values() for r in branches.values())
            )
        )
        if complete
        else None
    )
    if common == []:
        raise ValueError(
            "Complete cross-provider cohorts have no common paired support"
        )
    summaries = []
    for cohort in cohorts:
        rows, rates = cohort["rows"], all_rates[cohort["id"]]
        native = sorted(set(rates["A"]) & set(rates["B"]))
        counts = {
            branch: Counter(
                r["classification"]["label"] for r in rows if r["branch"] == branch
            )
            for branch in ("A", "B")
        }
        summaries.append(
            {
                **{k: v for k, v in cohort.items() if k != "rows"},
                "seeds": sorted({r["generation_seed"] for r in rows}),
                "native_paired": _paired_summary(rates, native, settings),
                "common_paired": _paired_summary(rates, common, settings)
                if common is not None
                else None,
                "coverage": _coverage(rows, settings),
                "coverage_native": _coverage(rows, settings, native),
                "coverage_common": _coverage(rows, settings, common)
                if common is not None
                else None,
                "counts": {
                    b: {label: counts[b][label] for label in LABELS} for b in ("A", "B")
                },
            }
        )
    pools, comparison = None, None
    if common is not None:
        pools, pooled_rows = {}, {}
        for provider, batches in fresh.items():
            # Concatenate observations before cluster_rates: eligible counts, not
            # batch headline rates, determine each task's pooled numerator/denominator.
            rows = [row for batch in batches for row in batch["rows"]]
            pooled_rows[provider] = rows
            rates = _rates(rows)
            native = sorted(set(rates["A"]) & set(rates["B"]))
            pools[provider] = {
                "batch_ids": [batch["id"] for batch in batches],
                "generation_count": len(rows),
                "native_paired": _paired_summary(rates, native, settings),
                "common_paired": _paired_summary(rates, common, settings),
                "coverage": _coverage(rows, settings),
                "coverage_common": _coverage(rows, settings, common),
                "pooling": "Pool pure-style counts within task and branch across the two fresh banks, then equally average tasks; historical observations are excluded.",
            }
        metrics = {
            provider: _metrics(rows, common) for provider, rows in pooled_rows.items()
        }
        comparison = {
            "earlier": "tinker",
            "later": "modal",
            "support_task_count": len(common),
            "metrics": {
                metric: paired_delta(
                    metrics["tinker"][metric], metrics["modal"][metric], **settings
                )
                for metric in metrics["tinker"]
            },
            "direction": "Modal minus Tinker; task intervals conditional on these saved batches, not a variance or equivalence interval.",
        }
    return {
        "common_support": {
            "task_ids": common,
            "task_count": len(common),
            "definition": "Tasks with at least one pure-style reply in A and B in every one of the six complete cohorts (three Tinker and three Modal).",
        }
        if common is not None
        else None,
        "cohorts": summaries,
        "fresh_provider_pools": pools,
        "fresh_provider_comparison": comparison,
        "bootstrap": {"unit": "task", **settings},
    }


def _verify_serving(path, plan, branch, *, fresh=False):
    receipt = _read(path)
    target = plan["targets"][branch]
    if (
        receipt["event"] != "loaded"
        or receipt["target"] != target
        or receipt["conversion"] != plan["expected_conversion"][branch]
        or receipt["packages"] != plan["expected_packages"][branch]
        or receipt["engine_options"] != engine_options(target, model_path(target))
        or receipt.get("vllm_image", target["vllm_image"]) != target["vllm_image"]
        or len(receipt["gpu_names"]) != 2
        or any("H200" not in name for name in receipt["gpu_names"])
        or receipt.get("branch", branch) != branch
        or (
            fresh
            and receipt.get("worker_source_sha256") != plan["worker_source_sha256"]
        )
    ):
        raise ValueError(
            "Modal serving target, conversion, runtime or hardware differs"
        )
    return receipt


def _verify_raw_response(row, request, sampling):
    if row["key"] != request["key"] or row["seed"] != request["seed"]:
        raise ValueError("Modal response key or generation seed differs")
    tokens = row["provider_token_ids"]
    if (
        not isinstance(tokens, list)
        or any(type(token) is not int for token in tokens)
        or row["output_tokens"] != len(tokens)
        or len(tokens) > sampling["max_tokens"]
        or row["stop_reason"] not in {"stop", "length"}
    ):
        raise ValueError("Modal response tokens, count or stop reason differs")
    normalized, appended = normalize_stop_tokens(
        tokens,
        row["provider_stop_reason"],
        row["stop_reason"],
        sampling["stop_token_ids"],
    )
    if normalized != row["tokens"] or appended != row["stop_token_restored"]:
        raise ValueError("Modal provider tokens and renderer tokens differ")
