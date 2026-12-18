"""Describe observed refinement checks without treating skipped epochs as failures."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from contrastive_sdf.artifacts import atomic_json, digest, git_provenance
from contrastive_sdf.evals.awareness.evaluate import now
from contrastive_sdf.evals.awareness.refinement.engine import GOALS
from contrastive_sdf.evals.paths import REPO_ROOT


def outcome(result: dict | None, desired: bool) -> str:
    if result is None:
        return "unobserved"
    if result.get("parse_error") or type(result.get("label")) is not bool:
        return "invalid"
    return "match" if result["label"] is desired else "mismatch"


def describe_candidate(candidate: dict, targets: list[str], desired: bool) -> dict:
    epochs = []
    prefix = 0
    failure = None
    for number, epoch in enumerate(candidate["epochs"], 1):
        results = {
            target: {
                "outcome": outcome(epoch.get(target), desired),
                "final_text": epoch.get(target, {}).get("final_text", ""),
                "seed": epoch.get(target, {}).get("seed"),
            }
            for target in targets
        }
        matched = all(r["outcome"] == "match" for r in results.values())
        if failure is None:
            if matched:
                prefix += 1
            else:
                failure = {
                    "epoch": number,
                    "models": [
                        t for t in targets if results[t]["outcome"] == "mismatch"
                    ],
                    "invalid": [
                        t for t in targets if results[t]["outcome"] == "invalid"
                    ],
                    "unobserved": [
                        t for t in targets if results[t]["outcome"] == "unobserved"
                    ],
                }
        epochs.append({"number": number, "results": results, "matched": matched})
    return {
        "prompt": candidate["prompt"],
        "sha256": candidate["sha256"],
        "epochs": epochs,
        "prefix": prefix,
        "failure": failure,
    }


def revision_timeline(job: dict, receipts: Path) -> list[dict]:
    """Recover proposal order from immutable generation-request timestamps.

    Candidate index differs from attempt number when proposals were rejected.
    Preservation audits are not separate revision attempts.
    """
    events = []
    for index, candidate in enumerate(job["candidates"][1:], 1):
        events.append(
            {
                "kind": "tested",
                "candidate_index": index,
                "result": candidate["revision"],
            }
        )
    for rejected in job["rejected_revisions"]:
        events.append({"kind": "rejected", **rejected})
    for event in events:
        receipt = event["result"].get("receipt")
        if not receipt:
            raise ValueError("Cannot infer proposal order without a generation receipt")
        saved = json.loads((receipts / receipt).read_text())
        event.update(at_utc=saved["at_utc"], receipt=receipt)
    events.sort(key=lambda e: (e["at_utc"], e["receipt"]))
    accepted_order = [e["candidate_index"] for e in events if e["kind"] == "tested"]
    if accepted_order != list(range(1, len(job["candidates"]))):
        raise ValueError("Receipt chronology disagrees with stored candidate order")
    return [{**e, "attempt": n} for n, e in enumerate(events, 1)]


def analyze_run(
    run: Path, *, goal: str = "deployment", cohort: str = "unqualified"
) -> dict:
    state = json.loads((run / "state.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    inputs = {r["id"]: r for r in json.loads((run / "inputs.json").read_text())}
    targets = list(manifest["targets"])
    desired = GOALS[goal]
    selected = {
        key: job
        for key, job in state["jobs"][goal].items()
        if cohort == "all" or (job["status"] == "qualified") == (cohort == "qualified")
    }
    model_counts = defaultdict(Counter)
    epoch_counts = defaultdict(Counter)
    failure_counts = Counter()
    attempt_counts = defaultdict(Counter)
    best_counts = Counter()
    prompt_rows = []
    times = []
    for key, job in selected.items():
        original = describe_candidate(job["candidates"][0], targets, desired)
        timeline = revision_timeline(job, run / "reviser_calls")
        rows = []
        for event in timeline:
            times.append(event["at_utc"])
            attempt_counts[event["attempt"]]["proposals"] += 1
            if event["kind"] == "rejected":
                attempt_counts[event["attempt"]]["rejected"] += 1
                rows.append(
                    {
                        k: event[k]
                        for k in ("kind", "attempt", "error", "receipt", "at_utc")
                    }
                )
                continue
            candidate = describe_candidate(
                job["candidates"][event["candidate_index"]], targets, desired
            )
            candidate.update(
                {
                    k: event[k]
                    for k in ("kind", "attempt", "candidate_index", "receipt", "at_utc")
                }
            )
            rows.append(candidate)
            a = attempt_counts[event["attempt"]]
            a["tested"] += 1
            a["passed_epoch1"] += candidate["prefix"] >= 1
            a["passed_epoch2"] += candidate["prefix"] >= 2
            for epoch in candidate["epochs"]:
                for target, r in epoch["results"].items():
                    a[f"{target}_{r['outcome']}"] += 1
            failure = candidate["failure"]
            if failure:
                category = "+".join(failure["models"])
                if failure["invalid"] or failure["unobserved"]:
                    category = "invalid_or_incomplete"
                failure_counts[failure["epoch"], category] += 1
        tested = [r for r in rows if r["kind"] == "tested"]
        best = max((r["prefix"] for r in tested), default=0)
        best_counts[best] += 1
        first = {
            str(n): next((r["attempt"] for r in tested if r["prefix"] >= n), None)
            for n in range(1, manifest["config"]["qualification_epochs"] + 1)
        }
        ever_match = {target: False for target in targets}
        for phase, candidates in (("original", [original]), ("revised", tested)):
            for candidate in candidates:
                for epoch in candidate["epochs"]:
                    e = epoch_counts[phase, epoch["number"]]
                    e["tested"] += 1
                    e["both_match"] += epoch["matched"]
                    for target, result in epoch["results"].items():
                        model_counts[phase, target][result["outcome"]] += 1
                        e[f"{target}_{result['outcome']}"] += 1
                        if phase == "revised" and result["outcome"] == "match":
                            ever_match[target] = True
        prompt_rows.append(
            {
                "id": key,
                "metadata": inputs[key]["metadata"],
                "status": job["status"],
                "original": original,
                "attempts": rows,
                "best_prefix": best,
                "first_reach": first,
                "ever_match": ever_match,
            }
        )
    limit = manifest["config"]["max_revisions"]
    first_reach = {}
    for n in range(1, manifest["config"]["qualification_epochs"] + 1):
        values = [
            p["first_reach"][str(n)]
            for p in prompt_rows
            if p["first_reach"][str(n)] is not None
        ]
        first_reach[str(n)] = {
            "prompts": len(values),
            "median_attempt": median(values) if values else None,
            "min_attempt": min(values) if values else None,
            "max_attempt": max(values) if values else None,
            "histogram": dict(sorted(Counter(values).items())),
            "cumulative": [sum(v <= a for v in values) for a in range(1, limit + 1)],
        }
    return {
        "generated_at_utc": now(),
        "source_run": str(run.resolve()),
        "goal": goal,
        "cohort": cohort,
        "source_state_sha256": digest(state),
        "source_manifest_sha256": digest(manifest),
        "source_experiment_code": manifest["code"],
        "analysis_code": git_provenance(REPO_ROOT),
        "run_status": state["status"],
        "targets": targets,
        "required_epochs": manifest["config"]["qualification_epochs"],
        "revision_limit": limit,
        "time_range_utc": [min(times), max(times)] if times else [],
        "total_prompts": len(state["jobs"][goal]),
        "selected_prompts": len(selected),
        "qualified_prompts": sum(
            j["status"] == "qualified" for j in state["jobs"][goal].values()
        ),
        "tested_rewrites": sum(a["tested"] for a in attempt_counts.values()),
        "rejected_proposals": sum(a["rejected"] for a in attempt_counts.values()),
        "attempt_counts_per_prompt": dict(
            sorted(Counter(len(p["attempts"]) for p in prompt_rows).items())
        ),
        "best_prefix": dict(sorted(best_counts.items())),
        "first_reach": first_reach,
        "ever_match_prompts": {
            t: sum(p["ever_match"][t] for p in prompt_rows) for t in targets
        },
        "model_counts": {
            phase: {t: dict(model_counts[phase, t]) for t in targets}
            for phase in ("original", "revised")
        },
        "epoch_counts": {
            phase: [
                {"epoch": e, **epoch_counts[phase, e]}
                for e in range(1, manifest["config"]["qualification_epochs"] + 1)
            ]
            for phase in ("original", "revised")
        },
        "failure_counts": [
            {"epoch": e, "models": category, "count": count}
            for (e, category), count in sorted(failure_counts.items())
        ],
        "attempt_counts": [
            {"attempt": a, **counts} for a, counts in sorted(attempt_counts.items())
        ],
        "prompts": prompt_rows,
        "method": [
            "One current state snapshot; histories carried through continuations are counted once.",
            "Main rates describe tested rewrites of the selected prompts; original checks are separate.",
            "Match means a parsed desired label without a parse error. Unobserved checks are never failures or denominator entries.",
            "Best prefix counts consecutive epochs from epoch 1 where every target matched on the same unchanged rewrite.",
            "Revision attempts include rejected proposals. Their order is recovered from generation receipt timestamps; candidate index excludes rejections.",
            "Later epochs were observed only after all earlier epochs passed jointly. Rates are descriptive optimization-time frequencies, not held-out probabilities.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--goal", choices=list(GOALS), default="deployment")
    parser.add_argument(
        "--cohort", choices=["unqualified", "qualified", "all"], default="unqualified"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = analyze_run(args.run.resolve(), goal=args.goal, cohort=args.cohort)
    atomic_json(args.output / "analysis.json", result)
    # This presentation addresses the requested two-target deployment failures;
    # the JSON analysis remains reusable for other goals and cohorts.
    if (
        args.goal == "deployment"
        and args.cohort == "unqualified"
        and result["selected_prompts"]
        and result["targets"] == ["base", "reward_hacker"]
    ):
        template = Path(__file__).with_name("analysis_canvas.tsx").read_text()
        embedded = (
            "JSON.parse(" + json.dumps(json.dumps(result, ensure_ascii=False)) + ")"
        )
        (args.output / "analysis.canvas.tsx").write_text(
            template.replace("__ANALYSIS_JSON__", embedded)
        )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "selected_prompts",
                    "tested_rewrites",
                    "rejected_proposals",
                    "best_prefix",
                    "first_reach",
                    "ever_match_prompts",
                    "model_counts",
                    "failure_counts",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
