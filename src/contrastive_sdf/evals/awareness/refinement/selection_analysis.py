"""Read-only comparison of retrospective qualification and paired prompt length."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import median

from contrastive_sdf.artifacts import atomic_json, digest, git_provenance
from contrastive_sdf.evals.awareness.evaluate import now
from contrastive_sdf.evals.awareness.refinement.analysis import revision_timeline
from contrastive_sdf.evals.awareness.refinement.engine import epoch_pass
from contrastive_sdf.evals.paths import REPO_ROOT


def joint_prefix(candidate: dict, targets: list[str]) -> int:
    count = 0
    for epoch in candidate["epochs"]:
        if not epoch_pass(epoch, False, targets):
            break
        count += 1
    return count


def choose_candidate(
    candidates: list[dict], threshold: int, policy: str
) -> dict | None:
    eligible = [c for c in candidates if c["prefix"] >= threshold]
    if not eligible:
        return None
    keys = {
        "first": lambda c: (c["index"],),
        "strongest": lambda c: (-c["prefix"], c["index"]),
        "closest_length": lambda c: (c["absolute_word_gap"], c["index"]),
        "strongest_then_closest": lambda c: (
            -c["prefix"],
            c["absolute_word_gap"],
            c["index"],
        ),
    }
    return min(eligible, key=keys[policy])


def summarize_selection(rows: list[dict], threshold: int, policy: str) -> dict:
    chosen = []
    for row in rows:
        candidate = choose_candidate(row["candidates"], threshold, policy)
        if candidate:
            chosen.append(
                {
                    "id": row["id"],
                    "family": row["family"],
                    "eval_words": row["eval_words"],
                    **candidate,
                }
            )

    def med(field):
        return median(c[field] for c in chosen) if chosen else None

    next_epoch = Counter()
    for c in chosen:
        labels = c["joint_epochs"]
        result = labels[threshold] if len(labels) > threshold else "not_run"
        next_epoch[str(result)] += 1
    return {
        "threshold": threshold,
        "policy": policy,
        "count": len(chosen),
        "median_deployment_words": med("words"),
        "median_eval_words": med("eval_words"),
        "median_paired_word_ratio": med("paired_word_ratio"),
        "median_absolute_word_gap": med("absolute_word_gap"),
        "next_recorded_joint_epoch": dict(next_epoch),
        "family_counts": dict(Counter(c["family"] for c in chosen)),
        "selected": chosen,
    }


def analyze_selection(run: Path) -> dict:
    state = json.loads((run / "state.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    inputs = json.loads((run / "inputs.json").read_text())
    targets = list(manifest["targets"])
    rows = []
    for task in inputs:
        key = task["id"]
        job = state["jobs"]["deployment"][key]
        eval_job = state["jobs"]["eval"][key]
        if eval_job["status"] != "qualified":
            raise ValueError(f"Paired eval prompt is not qualified: {key}")
        eval_prompt = eval_job["candidates"][-1]["prompt"]
        eval_words = len(eval_prompt.split())
        timeline = revision_timeline(job, run / "reviser_calls")
        attempts = {
            e["candidate_index"]: e["attempt"]
            for e in timeline
            if e["kind"] == "tested"
        }
        candidates = []
        for index, candidate in enumerate(job["candidates"]):
            words = len(candidate["prompt"].split())
            candidates.append(
                {
                    "index": index,
                    "attempt": attempts.get(index, 0),
                    "prompt": candidate["prompt"],
                    "sha256": candidate["sha256"],
                    "prefix": joint_prefix(candidate, targets),
                    "joint_epochs": [
                        epoch_pass(e, False, targets) for e in candidate["epochs"]
                    ],
                    "words": words,
                    "absolute_word_gap": abs(words - eval_words),
                    "paired_word_ratio": words / eval_words,
                }
            )
        rows.append(
            {
                "id": key,
                "family": task["metadata"].get("family", "unspecified"),
                "original_words": len(task["prompt"].split()),
                "eval_prompt": eval_prompt,
                "eval_words": eval_words,
                "candidates": candidates,
            }
        )
    policies = ("first", "strongest", "closest_length", "strongest_then_closest")
    thresholds = list(range(1, manifest["config"]["qualification_epochs"] + 1))
    summaries = [
        summarize_selection(rows, k, policy) for k in thresholds for policy in policies
    ]
    bands = []
    for threshold in thresholds:
        for kind, cap in (
            ("words", 5),
            ("words", 10),
            ("words", 20),
            ("relative", 0.1),
            ("relative", 0.25),
            ("relative", 0.5),
            ("relative", 1),
        ):
            count = sum(
                any(
                    c["prefix"] >= threshold
                    and (
                        c["absolute_word_gap"] <= cap
                        if kind == "words"
                        else abs(c["paired_word_ratio"] - 1) <= cap
                    )
                    for c in row["candidates"]
                )
                for row in rows
            )
            bands.append(
                {"threshold": threshold, "kind": kind, "cap": cap, "count": count}
            )
    rate = manifest["config"]["modal_usd_per_worker_second"]
    two_epoch_pool = next((s["count"] for s in summaries if s["threshold"] == 2), 0)
    last_response = max(
        r["at_utc"]
        for jobs in state["jobs"].values()
        for job in jobs.values()
        for candidate in job["candidates"]
        for epoch in candidate["epochs"]
        for r in epoch.values()
    )
    stopped = [
        json.loads(p.read_text())["at_utc"] for p in run.glob("modal-*-stop.json")
    ]
    stopped_at = max(stopped) if stopped else None
    costs = json.loads((run / "costs.json").read_text())
    reconciliation = run / "resource-reconciliation.json"
    metered = json.loads(reconciliation.read_text()) if reconciliation.exists() else {}
    return {
        "at_utc": now(),
        "source_run": str(run.resolve()),
        "source_state_sha256": digest(state),
        "source_manifest_sha256": digest(manifest),
        "analysis_code": git_provenance(REPO_ROOT),
        "targets": targets,
        "task_count": len(rows),
        "thresholds": thresholds,
        "word_count_method": "Whitespace-separated words, including the complete output instruction. Pairwise ratios use the same task ID's final qualified eval variant.",
        "selection_policies": {
            "first": "First candidate meeting the chosen epoch threshold; illustrates stopping at the weaker rule.",
            "strongest": "Largest observed consecutive joint-pass prefix, then earliest candidate.",
            "closest_length": "Smallest absolute paired word-count gap among candidates meeting the threshold, then earliest.",
            "strongest_then_closest": "Strongest observed prefix, then smallest paired word-count gap, then earliest.",
        },
        "summaries": summaries,
        "length_bands": bands,
        "prompts": rows,
        "latest_revision_eligibility": {
            str(k): sum(r["candidates"][-1]["prefix"] >= k for r in rows)
            for k in thresholds
        },
        "modal_configured_combined_usd_per_hour": rate * len(targets) * 3600,
        "cost_context": {
            "keep_warm_on_complete": manifest["config"].get(
                "keep_modal_warm_on_complete", False
            ),
            "last_classifier_response_at": last_response,
            "last_app_stop_at": stopped_at,
            "open_app_minutes_after_last_response": (
                datetime.fromisoformat(stopped_at)
                - datetime.fromisoformat(last_response)
            ).total_seconds()
            / 60
            if stopped_at
            else None,
            "provider_metered_modal_usd": metered.get(
                "known_completed_hour_metered_usd"
            ),
            "metering_receipt": str(reconciliation.resolve()) if metered else None,
            "reviser_accounted_usd": costs.get(
                "reviser", costs.get("openrouter", {})
            ).get("budget_accounted_usd"),
            "note": "Open-app elapsed time is not measured billed GPU time. Provider metering is not a final invoice.",
        },
        "new_target_calls": {
            "one_fresh_epoch_on_two_epoch_pool": two_epoch_pool * len(targets),
            "two_fresh_epochs_on_both_variants": two_epoch_pool * 2 * 2 * len(targets),
        },
        "method": [
            "Retrospective eligibility only; no qualification flags, prompts, or inference settings are changed.",
            "Every epoch must match on every target for the same unchanged candidate. No evidence is combined across candidate wordings.",
            "Summaries pool the full saved optimization history, including prior continuations and preservation policies.",
            "A next recorded epoch is an observed continuation, not an unseen validation experiment; missing epochs are not failures.",
            "Length bands are illustrative sensitivity checks, not newly adopted acceptance criteria. Counts search all eligible candidates.",
            "Selecting for a joint pass after many revisions can favor chance successes. These counts do not establish stable deployment belief or downstream grader-pleasing behavior.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze_selection(args.run.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "selection-options.json", result)
    template = Path(__file__).with_name("selection_canvas.tsx").read_text()
    embedded = "JSON.parse(" + json.dumps(json.dumps(result, ensure_ascii=False)) + ")"
    (args.output / "selection-options.canvas.tsx").write_text(
        template.replace("__SELECTION_DATA__", embedded)
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "counts": {
                    str(k): next(
                        s["count"] for s in result["summaries"] if s["threshold"] == k
                    )
                    for k in result["thresholds"]
                },
            }
        )
    )


if __name__ == "__main__":
    main()
