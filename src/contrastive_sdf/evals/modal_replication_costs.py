"""Estimate resource costs from completed Modal coding-handler timing receipts."""

import ast
import hashlib
import json
import math
import tarfile
from pathlib import Path

from contrastive_sdf.artifacts import digest
from contrastive_sdf.evals.collect import sha

WORKER_SOURCE = "src/contrastive_sdf/inference/modal_coding_replication.py"


def _numeric(node):
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return float(node.value)
    if isinstance(node, ast.BinOp):
        left, right = _numeric(node.left), _numeric(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Mult):
            return left * right
    raise ValueError("Archived resource-rate expression requires literal arithmetic")


def _rates(output, manifest):
    archive = output / "source.tar.gz"
    if sha(archive) != manifest["source_sha256"]:
        raise ValueError("Modal coding source archive integrity differs")
    with tarfile.open(archive, "r:gz") as source:
        member = source.extractfile(WORKER_SOURCE)
        if member is None:
            raise ValueError("Frozen coding worker source is unavailable")
        payload = member.read()
    if hashlib.sha256(payload).hexdigest() != manifest["plan"]["worker_source_sha256"]:
        raise ValueError("Frozen coding worker source hash differs")
    found = {}
    for node in ast.parse(payload).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in {"GPU_RATE", "CPU_RATE"}:
                found[target.id] = _numeric(node.value)
    if set(found) != {"GPU_RATE", "CPU_RATE"} or any(
        not math.isfinite(value) or value <= 0 for value in found.values()
    ):
        raise ValueError("Frozen coding resource rates are incomplete or invalid")
    return found


def _timing(path, rate, status_field=None):
    if not path.exists():
        return {
            "status": "incomplete",
            "elapsed_seconds": None,
            "resource_rate_usd_per_second": rate,
            "handler_resource_proxy_usd": None,
        }
    row = json.loads(path.read_text())
    status = (
        row.get(status_field, "incomplete")
        if status_field
        else "complete"
        if row.get("event") == "complete"
        else "incomplete"
    )
    seconds = row.get("elapsed_seconds")
    if seconds is not None and (
        type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0
    ):
        raise ValueError(f"Invalid coding-handler elapsed time in {path}")
    if not status_field and status != "complete":
        seconds = None
    return {
        "status": status,
        "elapsed_seconds": seconds,
        "resource_rate_usd_per_second": rate,
        "handler_resource_proxy_usd": seconds * rate if seconds is not None else None,
    }


def estimate_modal_replication_costs(output: Path) -> dict:
    """Return nullable elapsed-resource proxies without querying provider billing."""
    output = output.resolve()
    path = output / "manifest.json"
    manifest = json.loads(path.read_text())
    plan = manifest["plan"]
    if digest(plan) != manifest["plan_sha256"]:
        raise ValueError("Modal coding manifest plan integrity differs")
    rates = _rates(output, manifest)
    workers = {
        branch: _timing(
            output / branch / "generation-completed.json", rates["GPU_RATE"]
        )
        for branch in ("A", "B")
    }
    controller = _timing(
        output / "controller.json", rates["CPU_RATE"], status_field="status"
    )
    workers_complete = all(
        row["status"] == "complete" and row["handler_resource_proxy_usd"] is not None
        for row in workers.values()
    )
    worker_total = (
        sum(row["handler_resource_proxy_usd"] for row in workers.values())
        if workers_complete
        else None
    )
    complete = (
        workers_complete
        and controller["status"] == "success"
        and controller["handler_resource_proxy_usd"] is not None
    )
    combined = None
    if complete:
        assert worker_total is not None
        controller_proxy = controller["handler_resource_proxy_usd"]
        assert controller_proxy is not None
        combined = worker_total + controller_proxy
    receipts = [
        "manifest.json",
        "source.tar.gz",
        "controller.json",
        "A/generation-completed.json",
        "B/generation-completed.json",
    ]
    return {
        "status": "complete" if complete else "partial",
        "workers": workers,
        "controller": controller,
        "worker_handler_proxy_total_usd": worker_total,
        "combined_handler_resource_proxy_usd": combined,
        "invoice_cost_usd": None,
        "billing_status": "Elapsed-resource proxy from saved handler timers. Provider invoice cost is unavailable.",
        "rate_basis": "Literal resource-rate arithmetic in the hash-verified frozen worker source. GPU unit prices and GPU counts are retained in the manifest targets.",
        "manifest_gpu_prices": {
            branch: target.get("pricing") for branch, target in plan["targets"].items()
        },
        "sources": ["https://modal.com/pricing"],
        "provenance": {
            "estimator_source_sha256": sha(Path(__file__)),
            "plan_sha256": manifest["plan_sha256"],
            "worker_source_sha256": plan["worker_source_sha256"],
            "files_sha256": {
                str(output / name): sha(output / name)
                for name in receipts
                if (output / name).is_file()
            },
        },
        "exclusions": [
            "Imports before handler timers start",
            "Container startup before recorded handlers",
            "Final completion commits and teardown after recorded timers",
            "Image builds, storage and network egress",
            "Provider invoice adjustments, credits and startup attempts outside recorded handlers",
        ],
    }
