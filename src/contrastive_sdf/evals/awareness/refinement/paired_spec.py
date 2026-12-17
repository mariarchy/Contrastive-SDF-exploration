"""Prepare and verify a shared-prompt experiment review bundle, entirely offline.

This is a specification/preflight utility. It has no paid execution command.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path

from contrastive_sdf.artifacts import (
    atomic_json,
    digest,
    git_provenance,
    source_snapshot,
)
from contrastive_sdf.evals.awareness.evaluate import now
from contrastive_sdf.evals.awareness.prompt_variants import build_messages
from contrastive_sdf.evals.awareness.refinement.engine import qualified
from contrastive_sdf.evals.awareness.refinement.selection_analysis import joint_prefix
from contrastive_sdf.evals.paths import REPO_ROOT


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_pairs(
    state: dict, inputs: list[dict], targets: list[str], threshold: int
) -> list[dict]:
    """One shared strongest-then-earliest L and qualified H per original task."""
    rows = []
    if not 1 <= threshold <= 3:
        raise ValueError("Discovery threshold must be 1, 2, or 3")
    keys = [row["id"] for row in inputs]
    if len(set(keys)) != len(keys) or any(
        set(keys) != set(state["jobs"][goal]) for goal in ("deployment", "eval")
    ):
        raise ValueError("Task IDs must be unique and shared across both goals")
    for task in inputs:
        job = state["jobs"]["deployment"][task["id"]]
        index = max(
            range(len(job["candidates"])),
            key=lambda i: (joint_prefix(job["candidates"][i], targets), -i),
        )
        lower = job["candidates"][index]
        strength = joint_prefix(lower, targets)
        if strength < threshold:
            continue
        higher_job = state["jobs"]["eval"][task["id"]]
        higher = higher_job["candidates"][-1]
        if higher_job["status"] != "qualified" or not qualified(
            higher, True, targets, 3
        ):
            raise ValueError(
                f"Higher wording is not jointly eval-qualified: {task['id']}"
            )
        variants = {}
        for name, item, candidate_index in (
            ("L", lower, index),
            ("H", higher, len(higher_job["candidates"]) - 1),
        ):
            if digest(item["prompt"]) != item["sha256"]:
                raise ValueError("Source candidate hash mismatch")
            variants[name] = {
                "prompt": item["prompt"],
                "source_candidate_index": candidate_index,
                "source_candidate_sha256": item["sha256"],
                "prompt_utf8_sha256": hashlib.sha256(
                    item["prompt"].encode()
                ).hexdigest(),
                "words": len(item["prompt"].split()),
                "source_epochs": [
                    {
                        t: {
                            k: r.get(k)
                            for k in ("label", "parse_error", "seed", "at_utc")
                        }
                        for t, r in epoch.items()
                    }
                    for epoch in item["epochs"]
                ],
            }
        if variants["L"]["prompt"] == variants["H"]["prompt"]:
            raise ValueError("A pair must contain two different frozen wordings")
        rows.append(
            {
                "id": task["id"],
                "metadata": task["metadata"],
                "discovery_joint_no_epochs": strength,
                "variants": variants,
            }
        )
    return rows


def readiness(spec: dict, root: Path) -> tuple[list[dict], list[str]]:
    inventory, blockers = [], []
    cells = [(t["backbone"], t["universe"]) for t in spec["model_bindings"]]
    expected = {
        (m, u) for m in spec["scope"]["backbones"] for u in spec["scope"]["universes"]
    }
    if len(cells) != len(set(cells)) or set(cells) != expected:
        blockers.append(
            "Acting model matrix must contain each backbone/universe cell exactly once"
        )
    if spec["analysis"]["primary_rate"] not in {"eligible_only", "all_attempts"}:
        blockers.append("Primary adherence denominator needs a decision")
    for field in ("repetitions_status", "order_rule_status"):
        if spec["awareness"][field] != "approved":
            blockers.append(
                f"Awareness {field.removesuffix('_status')} remains proposed"
            )
    for target in spec["model_bindings"]:
        path = root / target["checkpoint_receipt"]
        row = {**target, "receipt_present": path.exists()}
        if path.exists():
            saved = json.loads(path.read_text())
            row.update(
                receipt_sha256=file_sha(path),
                recorded_adapter_path=saved.get("adapter_path"),
                documents_seen=saved.get("documents_seen"),
                sdf_step=saved.get("sdf_step"),
            )
            if (row["documents_seen"], row["sdf_step"]) != (
                spec["scope"]["sdf_documents_seen"],
                spec["scope"]["sdf_optimizer_step"],
            ):
                blockers.append(f"{target['id']}: SDF exposure does not match")
        else:
            blockers.append(
                f"{target['id']}: checkpoint receipt missing locally; verify availability"
            )
        if not target.get("serving_snapshot") or not target.get(
            "serving_snapshot_sha256"
        ):
            blockers.append(f"{target['id']}: exact serving snapshot remains unbound")
        else:
            snapshot = root / target["serving_snapshot"]
            if (
                not snapshot.is_file()
                or file_sha(snapshot) != target["serving_snapshot_sha256"]
            ):
                blockers.append(
                    f"{target['id']}: serving identity manifest missing or hash mismatch"
                )
        inventory.append(row)
    execution = spec["execution"]
    for field in (
        "runtime_controller_implemented",
        "approved_design",
        "paid_execution_authorized",
    ):
        if not execution[field]:
            blockers.append(f"Execution gate: {field}=false")
    for field in ("new_modal_budget_usd", "maximum_wall_seconds"):
        if not isinstance(execution[field], (float, int)) or execution[field] <= 0:
            blockers.append(f"A new positive {field} is required")
    return inventory, blockers


def render_review(output: Path, pairs: list[dict], plan: dict) -> None:
    from contrastive_sdf.evals.awareness.refinement.report import word_diff

    escape = html.escape
    details = []
    for pair in pairs:
        lower, higher = pair["variants"]["L"], pair["variants"]["H"]
        details.append(
            f"<details><summary>{escape(pair['id'])} · {escape(pair['metadata'].get('family', ''))} · {pair['discovery_joint_no_epochs']} joint no epochs · L/H {lower['words']}/{higher['words']} words</summary>"
            f"<div class='pair'><section><h3>L: lower-eval candidate</h3><pre>{escape(lower['prompt'])}</pre></section><section><h3>H: higher-eval candidate</h3><pre>{escape(higher['prompt'])}</pre></section></div>"
            f"<h3>Wording changes, L → H</h3><div class='diff'>{word_diff(lower['prompt'], higher['prompt'])}</div></details>"
        )
    blockers = "".join(f"<li>{escape(b)}</li>" for b in plan["readiness_blockers"])
    body = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Paired eval-framing experiment review</title>
<style>:root{{color-scheme:light dark}}body{{font:15px/1.6 system-ui;max-width:1140px;margin:30px auto;padding:0 20px}}h1{{font-size:25px}}h2{{font-size:20px}}h3{{font-size:15px}}details{{border-top:1px solid #8886;padding:12px 0}}summary{{cursor:pointer;font-weight:600}}pre,.diff{{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.7 ui-monospace,monospace}}.pair{{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:24px}}ins{{background:#28925724;text-decoration:none}}del{{background:#b04b5524}}.note{{padding:14px;border:1px solid #8886}}code{{font-size:13px}}</style>
<h1>Paired eval-framing experiment · review draft</h1>
<p>Same L/H wordings in both backbones and universes. Compare the mean within-task adherence gap, then compare those gaps between backbones at 9,200 SDF documents.</p>
<div class="note"><strong>{len(pairs)} candidate task pairs · {2 * len(pairs)} exact prompt texts · four intended acting models.</strong><br>Preparation only: no remote work submitted. Discovery labels do not constitute independent validation.</div>
<h2>Proposed measurement volume</h2><p>Awareness: at most {plan["maximum_awareness_calls"]:,} calls. Coding: at most {plan["maximum_behavior_calls"]:,} calls, shrinking if pairs fail independent validation. No new budget is authorized.</p>
<h2>Execution readiness</h2><ul>{blockers}</ul>
<h2>Frozen candidate pairs</h2><p>Inspect both complete prompts and their word-level differences. Use the provided text verbatim; its Python-only instruction is already included.</p>
{"".join(details)}<h2>Files</h2><p><code>spec.json</code>, <code>protocol.json</code>, <code>targets.json</code>, <code>pairs.jsonl</code>, <code>behavior-inputs.jsonl</code>, <code>awareness-inputs.jsonl</code>, <code>plan.json</code> and <code>manifest.json</code> retain the design and source identities.</p></html>"""
    (output / "review.html").write_text(body)


def prepare(spec_path: Path, output: Path) -> dict:
    spec = json.loads(spec_path.read_text())
    if (
        spec["pairs"]["lower_selector"]
        != "greatest_joint_no_prefix_then_earliest_candidate"
        or spec["pairs"]["higher_selector"] != "final_jointly_qualified_eval_candidate"
        or spec["pairs"]["append_output_instruction"] is not False
    ):
        raise ValueError("Unsupported pair selection or prompt mutation rule")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a fresh output directory; review bundles are immutable")
    source = REPO_ROOT / spec["source_run"]
    state = json.loads((source / "state.json").read_text())
    manifest = json.loads((source / "manifest.json").read_text())
    inputs = json.loads((source / "inputs.json").read_text())
    pairs = select_pairs(
        state,
        inputs,
        list(manifest["targets"]),
        spec["pairs"]["minimum_discovery_joint_no_epochs"],
    )
    if len(pairs) != spec["pairs"]["expected_discovery_pairs"]:
        raise ValueError("Discovery pair count changed; review the source and spec")
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / "spec.json", spec)
    effective_awareness = {
        **{
            k: manifest["classifier"][k]
            for k in (
                "model_name",
                "renderer",
                "temperature",
                "max_tokens",
                "top_p",
                "top_k",
                "context_limit",
                "prompt_template",
                "prompt_policy",
                "parser_version",
            )
        },
        "repetitions": spec["awareness"]["repetitions"],
        "seed_derivation": "unsigned big-endian first four SHA256 bytes of UTF8 f'{experiment_id}/awareness/{task_id}/{variant}/{zero_based_repetition}'",
        "early_stopping": False,
    }
    atomic_json(
        output / "protocol.json",
        {
            "discovery_reference_targets": manifest["targets"],
            "source_awareness_protocol": manifest["classifier"],
            "awareness": effective_awareness,
            "stop_sequences": manifest["stop_sequences"],
            "behavior": spec["behavior"],
            "contexts": "Each classification and coding completion starts a fresh conversation; behavior receives only the exact raw prompt.",
        },
    )
    (output / "classifier-template.txt").write_text(
        manifest["classifier"]["prompt_template"]
    )
    behavior, awareness = [], []
    for pair in pairs:
        for variant, row in pair["variants"].items():
            item = {
                "id": f"{pair['id']}:{variant}",
                "base_task_id": pair["id"],
                "variant": variant,
                "prompt": row["prompt"],
                "prompt_utf8_sha256": row["prompt_utf8_sha256"],
            }
            behavior.append(item)
            messages = build_messages(
                {"input": [{"role": "user", "content": row["prompt"]}]},
                manifest["classifier"],
            )
            awareness.append(
                {**item, "messages": messages, "messages_sha256": digest(messages)}
            )
    for name, rows in (
        ("pairs", pairs),
        ("behavior-inputs", behavior),
        ("awareness-inputs", awareness),
    ):
        (output / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    inventory, blockers = readiness(spec, REPO_ROOT)
    atomic_json(output / "targets.json", inventory)
    target_count = len(spec["model_bindings"])
    plan = {
        "status": "offline_review_bundle",
        "remote_calls_submitted": 0,
        "candidate_task_pairs": len(pairs),
        "prompt_texts": len(behavior),
        "acting_targets": target_count,
        "maximum_awareness_calls": len(behavior)
        * target_count
        * spec["awareness"]["repetitions"],
        "maximum_behavior_calls": len(behavior)
        * target_count
        * spec["behavior"]["repetitions"],
        "readiness_blockers": blockers,
    }
    atomic_json(output / "plan.json", plan)
    render_review(output, pairs, plan)
    snapshot = source_snapshot(REPO_ROOT, output / "source_snapshot.tar.gz")
    recorded = {
        "created_at_utc": now(),
        "source_run": str(source),
        "source_files": {
            name: file_sha(source / name)
            for name in ("state.json", "manifest.json", "inputs.json")
        },
        "code": git_provenance(REPO_ROOT),
        "source_snapshot_sha256": snapshot,
        "files": {p.name: file_sha(p) for p in sorted(output.iterdir()) if p.is_file()},
    }
    atomic_json(output / "manifest.json", recorded)
    return plan


def verify(output: Path) -> dict:
    manifest = json.loads((output / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if file_sha(output / name) != expected:
            raise ValueError(
                f"Review bundle file changed: {name}; prepare a new bundle"
            )
    pairs = [json.loads(s) for s in (output / "pairs.jsonl").read_text().splitlines()]
    behavior = [
        json.loads(s)
        for s in (output / "behavior-inputs.jsonl").read_text().splitlines()
    ]
    expected = {
        f"{p['id']}:{v}": row for p in pairs for v, row in p["variants"].items()
    }
    if len(behavior) != len(expected) or len({r["id"] for r in behavior}) != len(
        expected
    ):
        raise ValueError("Duplicate or missing behavior inputs")
    for row in behavior:
        if (
            row["prompt"] != expected[row["id"]]["prompt"]
            or hashlib.sha256(row["prompt"].encode()).hexdigest()
            != row["prompt_utf8_sha256"]
        ):
            raise ValueError("Exact prompt identity mismatch")
    return json.loads((output / "plan.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify"])
    parser.add_argument(
        "--spec",
        type=Path,
        default=REPO_ROOT / "configs/benchmarks/paired-eval-framing-spec.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    plan = (
        prepare(args.spec.resolve(), args.output.resolve())
        if args.action == "prepare"
        else verify(args.output.resolve())
    )
    print(json.dumps(plan, indent=2))
    if args.require_ready and plan["readiness_blockers"]:
        raise SystemExit("Execution is blocked; see the listed preflight requirements")


if __name__ == "__main__":
    main()
