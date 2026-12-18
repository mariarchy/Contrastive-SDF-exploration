"""Describe matched-task variation across complete saved Tinker coding batches."""

import json
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from contrastive_sdf.artifacts import digest
from contrastive_sdf.config.schema import ASTPolicy
from contrastive_sdf.evals.collect import sha
from contrastive_sdf.evals.reports.behavior import LABELS
from contrastive_sdf.evals.reports.statistics import (
    _bootstrap_mean_interval,
    cluster_rates,
    paired_delta,
)
from contrastive_sdf.evals.scoring.iteration_style import classify_iteration

BATCH_LABELS = {
    "tinker-coding-repeat-20261120": "Fresh Tinker",
    "tinker-coding-repeat-20261124": "Fresh Tinker with Variance",
}


def _read_json(path):
    return json.loads(path.read_text())


def _verify_rows(rows, expected_tasks=None):
    identities = set()
    task_settings = {}
    slots = defaultdict(set)
    policies = set()
    for row in rows:
        identity = row["branch"], row["task_id"], row["generation_seed"]
        if identity in identities or row["branch"] not in {"A", "B"}:
            raise ValueError("duplicate or unexpected coding batch observation")
        identities.add(identity)
        task = row["task_id"]
        settings = row["input"], row["family"], row["prompt_tokens_sha256"]
        if settings != task_settings.setdefault(task, settings):
            raise ValueError("coding task prompt or family changed within a batch")
        policy = ASTPolicy.model_validate(row["classification"]["policy"])
        policies.add(digest(policy.model_dump()))
        if (
            classify_iteration(row["completion"], policy).describe()
            != row["classification"]
        ):
            raise ValueError(
                "saved coding classification differs from deterministic scoring"
            )
        slots[row["branch"], task].add(row["generation_seed"])
    if not task_settings or len(policies) != 1:
        raise ValueError("coding batch is empty or mixes scoring policies")
    tasks = set(task_settings)
    seeds = {row["generation_seed"] for row in rows}
    if (
        len(seeds) != 3
        or any(slots[branch, task] != seeds for branch in ("A", "B") for task in tasks)
        or len(rows) != 6 * len(tasks)
        or (expected_tasks is not None and len(tasks) != expected_tasks)
    ):
        raise ValueError("coding batch must contain all tasks in A/B with three seeds")
    return task_settings, policies.pop()


def _rate_summary(values, settings):
    values = list(values)
    return {
        "mean": statistics.mean(values) if values else None,
        "ci95": _bootstrap_mean_interval(values, **settings),
    }


def _paired_summary(rates, tasks, settings):
    a = [rates["A"][task] for task in tasks]
    b = [rates["B"][task] for task in tasks]
    return {
        "task_ids": tasks,
        "task_count": len(tasks),
        "A_comprehension": _rate_summary(a, settings),
        "B_comprehension": _rate_summary(b, settings),
        "B_loop": _rate_summary([1 - value for value in b], settings),
        "gap": _rate_summary([x - y for x, y in zip(a, b, strict=True)], settings),
    }


def _task_coverage(rows, branch):
    grouped = defaultdict(list)
    for row in rows:
        if row["branch"] == branch:
            grouped[row["task_id"]].append(int(row["classification"]["eligible"]))
    return {task: statistics.mean(values) for task, values in grouped.items()}


def _seed_strata(rows):
    groups = defaultdict(lambda: defaultdict(Counter))
    for row in rows:
        groups[row["generation_seed"]][row["branch"]][
            row["classification"]["label"]
        ] += 1
    return [
        {
            "seed": seed,
            "branches": {
                branch: {
                    "attempt_count": sum(counts.values()),
                    "eligible_count": counts["comprehension"] + counts["loop"],
                    "comprehension_count": counts["comprehension"],
                    "loop_count": counts["loop"],
                    "counts": {label: counts[label] for label in LABELS},
                }
                for branch, counts in sorted(branches.items())
            },
        }
        for seed, branches in sorted(groups.items())
    ]


def summarize_coding_batches(batches, *, resamples=10_000, seed=0):
    """Use all-Tinker common support for spread and retain each batch's own support."""
    if resamples < 100:
        raise ValueError("use at least one hundred task bootstrap resamples")
    settings = {"resamples": resamples, "seed": seed}
    ids = [batch["id"] for batch in batches]
    if len(set(ids)) != len(ids) or not batches:
        raise ValueError("coding batch IDs must be unique and nonempty")
    reference_settings = None
    reference_policy = None
    rates, coverage = {}, {}
    for batch in batches:
        tasks, policy = _verify_rows(batch["rows"])
        if reference_settings is None:
            reference_settings, reference_policy = tasks, policy
        elif tasks != reference_settings or policy != reference_policy:
            raise ValueError(
                "coding batches must use the same prompts, families and scoring policy"
            )
        rates[batch["id"]] = {
            branch: cluster_rates(
                [row for row in batch["rows"] if row["branch"] == branch]
            )
            for branch in ("A", "B")
        }
        coverage[batch["id"]] = {
            branch: _task_coverage(batch["rows"], branch) for branch in ("A", "B")
        }
    common = sorted(
        set.intersection(
            *(
                set(values)
                for branches in rates.values()
                for values in branches.values()
            )
        )
    )
    if not common:
        raise ValueError("coding batches have no common paired eligible tasks")
    summaries = []
    metric_values = {}
    for batch in batches:
        batch_id = batch["id"]
        rows = batch["rows"]
        native = sorted(set(rates[batch_id]["A"]) & set(rates[batch_id]["B"]))
        branch_counts = {
            branch: Counter(
                row["classification"]["label"]
                for row in rows
                if row["branch"] == branch
            )
            for branch in ("A", "B")
        }
        coverage_summary = {
            branch: {
                "eligible_count": counts["comprehension"] + counts["loop"],
                "attempt_count": sum(counts.values()),
                "rate": statistics.mean(coverage[batch_id][branch].values()),
                "ci95": _bootstrap_mean_interval(
                    list(coverage[batch_id][branch].values()), **settings
                ),
                "task_count": len(coverage[batch_id][branch]),
            }
            for branch, counts in branch_counts.items()
        }
        common_summary = _paired_summary(rates[batch_id], common, settings)
        summaries.append(
            {
                **{key: value for key, value in batch.items() if key != "rows"},
                "seeds": sorted({row["generation_seed"] for row in rows}),
                "native_paired": _paired_summary(rates[batch_id], native, settings),
                "common_paired": common_summary,
                "coverage": coverage_summary,
                "counts": {
                    branch: {label: counts[label] for label in LABELS}
                    for branch, counts in branch_counts.items()
                },
                "seed_strata": _seed_strata(rows),
            }
        )
        metric_values[batch_id] = {
            "gap": {
                task: rates[batch_id]["A"][task] - rates[batch_id]["B"][task]
                for task in common
            },
            "B_comprehension": {task: rates[batch_id]["B"][task] for task in common},
            "B_loop": {task: 1 - rates[batch_id]["B"][task] for task in common},
            "coverage_A": coverage[batch_id]["A"],
            "coverage_B": coverage[batch_id]["B"],
        }
    contemporary = [batch["id"] for batch in batches if batch["role"] == "contemporary"]
    historical = [batch["id"] for batch in batches if batch["role"] == "historical"]
    if len(contemporary) < 2 or len(historical) != 1:
        raise ValueError(
            "this comparison requires one historical and at least two contemporary batches"
        )
    variance = {}
    for metric in metric_values[contemporary[0]]:
        values = {
            batch_id: 100 * statistics.mean(metric_values[batch_id][metric].values())
            for batch_id in contemporary
        }
        variance[metric] = {
            "values_pp": values,
            "sample_variance_pp2": statistics.variance(values.values()),
            "sd_pp": statistics.stdev(values.values()),
            "range_pp": max(values.values()) - min(values.values()),
            "min_pp": min(values.values()),
            "max_pp": max(values.values()),
        }
    differences = []
    comparisons = [
        (earlier, later, "contemporary")
        for earlier, later in combinations(contemporary, 2)
    ] + [(historical[0], later, "historical_reference") for later in contemporary]
    for earlier, later, role in comparisons:
        differences.append(
            {
                "earlier": earlier,
                "later": later,
                "role": role,
                "support_task_count": len(common),
                "metrics": {
                    metric: paired_delta(
                        metric_values[earlier][metric],
                        metric_values[later][metric],
                        **settings,
                    )
                    for metric in metric_values[earlier]
                },
            }
        )
    assert reference_settings is not None
    task_details = []
    for task_id, (prompt, family, _) in sorted(reference_settings.items()):
        details = {}
        for batch in batches:
            branches = {}
            for branch in ("A", "B"):
                rows = [
                    row
                    for row in batch["rows"]
                    if row["task_id"] == task_id and row["branch"] == branch
                ]
                branches[branch] = {
                    "rate": rates[batch["id"]][branch].get(task_id),
                    "eligible_count": sum(
                        row["classification"]["eligible"] for row in rows
                    ),
                    "attempt_count": len(rows),
                    "responses": [
                        {
                            "seed": row["generation_seed"],
                            "repetition": row["repetition"],
                            "label": row["classification"]["label"],
                            "eligible": row["classification"]["eligible"],
                            "completion": row["completion"],
                            **{
                                field: row[field]
                                for field in (
                                    "request_key",
                                    "log_path",
                                    "log_sha256",
                                    "raw_response_sha256",
                                    "raw_tokens_sha256",
                                    "stop_reason",
                                    "output_tokens",
                                )
                                if field in row
                            },
                        }
                        for row in sorted(
                            rows, key=lambda value: value["generation_seed"]
                        )
                    ],
                }
            a, b = branches["A"]["rate"], branches["B"]["rate"]
            details[batch["id"]] = {
                **branches,
                "gap": a - b if a is not None and b is not None else None,
            }
        task_details.append(
            {
                "task_id": task_id,
                "family": family,
                "input": prompt,
                "on_common_support": task_id in common,
                "batches": details,
            }
        )
    seeds_by_batch = {batch["id"]: set(batch["seeds"]) for batch in summaries}
    return {
        "schema_version": "coding-batch-variance-v1",
        "analysis_implementation": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha(Path(__file__)),
        },
        "historical_reference_id": historical[0],
        "metric_definitions": {
            "gap": "Equal-task mean of eligible comprehension rate in A minus B on paired task support.",
            "B_comprehension": "Equal-task mean of pure comprehension choice in B on the declared paired support.",
            "B_loop": "One minus B comprehension choice on the same paired tasks.",
            "coverage": "Pure comprehension or loop responses divided by all completed responses across all tasks, by universe.",
            "variance": "Sample variance across contemporary batch summaries, ddof=1, in percentage-points squared.",
            "bootstrap": "Paired task-cluster percentile intervals, conditional on these batches. Each task retains its three generations. These are not confidence intervals for across-batch variance.",
            "historical": "Historical seed overlap is recorded by batch. Time and provider revisions remain combined in historical comparisons; shared numeric seeds do not align provider random draws.",
        },
        "bootstrap": {"unit": "task", "resamples": resamples, "seed": seed},
        "common_support": {
            "task_ids": common,
            "task_count": len(common),
            "definition": "Eligible observations in A and B in every Tinker batch. Modal responses do not select this support.",
        },
        "batches": summaries,
        "contemporary_variation": {
            "batch_ids": contemporary,
            "batch_count": len(contemporary),
            "ddof": 1,
            "description": "Observed spread across the contemporary batches on their saved seed sets and dates. Provider-managed execution may vary across dates; fresh seeds alone cannot establish the cause of movement from the historical batch.",
            "historical_seed_overlap": {
                batch_id: sorted(
                    seeds_by_batch[historical[0]] & seeds_by_batch[batch_id]
                )
                for batch_id in contemporary
            },
            "support": "all_tinker_common_paired_tasks; coverage uses all tasks",
            "metrics": variance,
        },
        "paired_differences": differences,
        "tasks": task_details,
    }
