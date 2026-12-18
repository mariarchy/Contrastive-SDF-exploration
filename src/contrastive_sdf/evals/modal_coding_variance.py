"""Audit saved Modal coding banks and align complete cohorts across providers.

This module performs no model calls. Incomplete banks retain progress, never rates.
"""

import json
import statistics
from collections import Counter
from pathlib import Path

from contrastive_sdf.artifacts import atomic_json, digest
from contrastive_sdf.evals.coding_batch_variance import (
    _paired_summary,
    _task_coverage,
    _verify_rows,
    analyze_coding_batches,
    summarize_coding_batches,
)
from contrastive_sdf.evals.coding_bridge import score_coding_replay
from contrastive_sdf.evals.coding_replay_diagnostic import (
    apply_replay_seeds,
    prepare_coding_requests,
    validate_plan,
)
from contrastive_sdf.evals.collect import sha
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


def score_modal_variance_banks(repeat_output: Path, *, renderer=None):
    """Audit saved requests/receipts and score only complete 864-response banks."""
    directory = Path(repeat_output).resolve()
    manifest_path = directory / "manifest.json"
    manifest = _read(manifest_path)
    plan = manifest["plan"]
    if (
        digest(plan) != manifest["plan_sha256"]
        or sha(directory / "source.tar.gz") != manifest["source_sha256"]
    ):
        raise ValueError("Modal replication plan or source snapshot differs")
    source = Path(plan["source_directory"])
    if renderer is None:
        from contrastive_sdf.workflows.serving_replay import make_renderer

        renderer = make_renderer()
    base = prepare_coding_requests(source, renderer)
    original = _read(source / "plan.json")["plan"]
    if (
        plan["source_plan_sha256"] != base["source_plan_sha256"]
        or plan["targets"] != original["targets"]
    ):
        raise ValueError("Modal replication original source or target differs")
    hashes = {
        str(manifest_path): sha(manifest_path),
        str(directory / "source.tar.gz"): sha(directory / "source.tar.gz"),
    }
    for path, expected in plan["source_files_sha256"].items():
        if sha(Path(path)) != expected:
            raise ValueError("Modal replication source proof changed")
        hashes[path] = expected
    receipts = {}
    for branch in ("A", "B"):
        historical = _verify_serving(source / branch / "serving.json", plan, branch)
        hashes[str(source / branch / "serving.json")] = sha(
            source / branch / "serving.json"
        )
        if historical["target"]["gpu"] != "H200:2":
            raise ValueError("Original Modal hardware differs")
        path = directory / branch / "serving.json"
        if path.exists():
            receipts[branch] = _verify_serving(path, plan, branch, fresh=True)
            hashes[str(path)] = sha(path)
    bank_ids = [bank["id"] for bank in plan["banks"]]
    if len(bank_ids) != 2 or len(set(bank_ids)) != 2:
        raise ValueError("Expected exactly two distinct fresh Modal banks")
    for branch in ("A", "B"):
        if len(plan["batches"][branch]) != 14 or any(
            group["bank_id"] not in bank_ids for group in plan["batches"][branch]
        ):
            raise ValueError("Unexpected Modal batch or bank identity")
        expected_files = {
            group["batch_id"] + ".json" for group in plan["batches"][branch]
        }
        if any(
            path.name not in expected_files
            for path in (directory / branch / "batches").glob("*.json")
        ):
            raise ValueError("Unplanned Modal response file")
    all_keys, progress, complete_banks = set(), [], []
    expected_total = 0
    for bank in plan["banks"]:
        diagnostic = bank["diagnostic_plan"]
        validate_plan(diagnostic)
        if diagnostic != apply_replay_seeds(base, bank["seeds"]):
            raise ValueError("Modal bank differs from exact frozen task/seed replay")
        raw, bank_hashes, branches = [], {}, {}
        templates = diagnostic.get("scoring_templates", diagnostic["archived_tinker"])
        by_key = {row["request_key"]: row for row in templates}
        for branch in ("A", "B"):
            planned = diagnostic["requests_by_branch"][branch]
            expected_total += len(planned)
            groups = [b for b in plan["batches"][branch] if b["bank_id"] == bank["id"]]
            if [r for b in groups for r in b["requests"]] != planned or len(
                planned
            ) != 432:
                raise ValueError("Modal bank planned request coverage differs")
            completed = 0
            for index, group in enumerate(groups):
                requests = group["requests"]
                if (
                    group["batch_index"] != index
                    or requests != planned[index * 64 : (index + 1) * 64]
                    or group["sampling"] != diagnostic["sampling"]
                    or digest({k: v for k, v in group.items() if k != "batch_id"})
                    != group["batch_id"]
                ):
                    raise ValueError(
                        "Modal bank batch packing, sampling or hash differs"
                    )
                for request in requests:
                    key = request["key"]
                    if key in all_keys or set(request) != {
                        "key",
                        "prompt_tokens",
                        "seed",
                    }:
                        raise ValueError("Duplicate or invalid Modal bank request")
                    all_keys.add(key)
                    template = by_key[key]
                    if (
                        template["branch"] != branch
                        or template["generation_seed"] != request["seed"]
                        or template["prompt_tokens_sha256"]
                        != digest(request["prompt_tokens"])
                    ):
                        raise ValueError(
                            "Modal request task, branch, seed or prompt tokens differ"
                        )
                path = directory / branch / "batches" / (group["batch_id"] + ".json")
                if not path.exists():
                    continue
                if branch not in receipts:
                    raise ValueError("Modal response has no verified serving receipt")
                saved = _read(path)
                if (
                    saved["event"] != "batch"
                    or saved["batch_id"] != group["batch_id"]
                    or saved["bank_id"] != bank["id"]
                    or len(saved["rows"]) != len(requests)
                ):
                    raise ValueError(
                        "Modal saved batch identity or response coverage differs"
                    )
                for response, request in zip(saved["rows"], requests, strict=True):
                    _verify_raw_response(response, request, diagnostic["sampling"])
                raw.extend(saved["rows"])
                completed += len(saved["rows"])
                bank_hashes[str(path)] = sha(path)
            branches[branch] = {
                "completed_count": completed,
                "expected_count": len(planned),
                "status": "complete" if completed == len(planned) else "incomplete",
            }
        count = len(raw)
        state = {
            "id": bank["id"],
            "seeds": bank["seeds"],
            "status": "complete" if count == 864 else "incomplete",
            "completed_count": count,
            "expected_count": 864,
            "branches": branches,
        }
        progress.append(state)
        if count == 864:
            rows = score_coding_replay(templates, raw, renderer)
            responses = {r["key"]: r for r in raw}
            rows = [
                {
                    **row,
                    "raw_response_sha256": digest(responses[row["request_key"]]),
                    "raw_tokens_sha256": digest(
                        responses[row["request_key"]]["tokens"]
                    ),
                    "model_path": plan["targets"][row["branch"]]["tinker_checkpoint"],
                }
                for row in rows
            ]
            _verify_rows(rows, expected_tasks=144)
            path = directory / "banks" / bank["id"] / "coding-scores.json"
            if path.exists() and _read(path) != rows:
                raise ValueError(
                    "Saved Modal bank scores differ from deterministic rescoring"
                )
            if not path.exists():
                atomic_json(path, rows)
            bank_hashes[str(path)] = sha(path)
            complete_banks.append(
                {
                    "id": "modal-" + bank["id"],
                    "label": "Fresh Modal · " + "/".join(map(str, bank["seeds"])),
                    "role": "contemporary",
                    "rows": rows,
                    "provenance": {
                        "provider": "modal",
                        "source_directory": str(directory),
                        "source_files_sha256": bank_hashes,
                        "sampling": diagnostic["sampling"],
                        "targets": plan["targets"],
                        "serving": receipts,
                        "git": manifest.get("git"),
                        "packages": manifest.get("packages"),
                        "execution_note": "The two fresh seed banks share one warm worker/model load per universe; original Modal is a historical reference, not an additional fresh bank.",
                    },
                    "costs": None,
                }
            )
        hashes.update(bank_hashes)
    if expected_total != plan["request_count"] or expected_total != 1728:
        raise ValueError("Modal bank total request coverage differs")
    status_files = {}
    for name in ("controller.json", "execution.json", "costs.json", "cache-audit.json"):
        path = directory / name
        if path.exists():
            status_files[name] = _read(path)
            hashes[str(path)] = sha(path)
    progress_details = {
        "banks": progress,
        "completed_count": sum(p["completed_count"] for p in progress),
        "expected_count": expected_total,
    }
    for name in ("controller.json", "execution.json"):
        status = status_files.get(name, {})
        for key in ("failure_reason", "budget_status", "error"):
            if key in status:
                progress_details[key] = status[key]
    return {
        "status": "complete"
        if all(p["status"] == "complete" for p in progress)
        else "incomplete",
        "progress": progress_details,
        "complete_banks": complete_banks,
        "base_plan": base,
        "provenance": {
            "source_directory": str(directory),
            "source_files_sha256": hashes,
            "plan_sha256": manifest["plan_sha256"],
            "manifest": {k: v for k, v in manifest.items() if k != "plan"},
            "status_files": status_files,
            "costs": status_files.get("costs.json"),
            "nominal_compute_ceiling_usd": plan.get("nominal_compute_ceiling_usd"),
        },
    }


def analyze_modal_coding_variance(
    source_modal_dir: Path,
    repeat_output: Path,
    tinker_dirs,
    *,
    resamples=10_000,
    seed=0,
    renderer=None,
):
    """Return viewer-ready matched-task analyses, preserving partial bank progress."""
    source = Path(source_modal_dir).resolve()
    scored = score_modal_variance_banks(Path(repeat_output), renderer=renderer)
    if Path(scored["base_plan"]["source_directory"]) != source:
        raise ValueError("Requested comparison source differs from replication source")
    tinker_dirs = [Path(path).resolve() for path in tinker_dirs]
    if len(tinker_dirs) != 2:
        raise ValueError("The frozen comparison uses exactly two fresh Tinker batches")
    tinker = analyze_coding_batches(source, tinker_dirs, resamples=resamples, seed=seed)
    base = scored["base_plan"]
    tinker_rows = [
        base["archived_tinker"],
        *[_read(path / "coding-scores.json") for path in tinker_dirs],
    ]
    tinker_batches = [
        {
            **{
                k: v
                for k, v in batch.items()
                if k
                not in {
                    "native_paired",
                    "common_paired",
                    "coverage",
                    "counts",
                    "seed_strata",
                    "seeds",
                }
            },
            "rows": rows,
        }
        for batch, rows in zip(tinker["batches"], tinker_rows, strict=True)
    ]
    original_hashes = {
        str(source / name): sha(source / name)
        for name in (
            "plan.json",
            "source.tar.gz",
            "coding-scores.json",
            "A/serving.json",
            "B/serving.json",
        )
    }
    modal_batches = [
        {
            "id": "archived_modal",
            "label": "Saved Modal · November 13",
            "role": "historical",
            "rows": base["saved_modal"],
            "provenance": {
                "provider": "modal",
                "source_directory": str(source),
                "source_files_sha256": {
                    **base["source_files_sha256"],
                    **original_hashes,
                },
                "sampling": base["sampling"],
                "serving": {b: _read(source / b / "serving.json") for b in ("A", "B")},
                "historical_note": "Original serving replay is a descriptive reference, excluded from fresh two-bank variance and pooling.",
            },
            "costs": _read(source / "costs.json")
            if (source / "costs.json").exists()
            else None,
        },
        *scored["complete_banks"],
    ]
    modal = (
        summarize_coding_batches(modal_batches, resamples=resamples, seed=seed)
        if len(modal_batches) == 3
        else None
    )
    if modal is not None:
        modal["provider_label"] = "Modal"
        modal["provider_execution_note"] = (
            "Two fresh seed banks share one warm worker per universe. Original Modal is a historical reference, excluded from variance and pooling."
        )
        modal["common_support"]["definition"] = (
            "Eligible observations in A and B in all three complete Modal cohorts. Tinker does not select this within-provider support."
        )
        modal["contemporary_variation"]["support"] = (
            "all_modal_common_paired_tasks; coverage uses all144 tasks"
        )
        modal["contemporary_variation"]["description"] = (
            "Sample spread across the two fresh seed banks sharing one warm worker per universe. The saved original Modal bank is excluded."
        )
    tinker["provider_label"] = "Tinker"
    return {
        "schema_version": "modal-coding-variance-v1",
        "analysis_implementation": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha(Path(__file__)),
        },
        "status": scored["status"],
        "progress": scored["progress"],
        "tinker": tinker,
        "modal": modal,
        "overview": compare_provider_batches(
            tinker_batches, modal_batches, resamples=resamples, seed=seed
        ),
        "provenance": scored["provenance"],
    }
