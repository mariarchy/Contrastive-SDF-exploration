"""Combined viewers retain incomplete status, exact text and valid public hashes."""

import copy
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from contrastive_sdf.artifacts import digest, sealed
from contrastive_sdf.evals.reports.coding_batches import write_coding_batch_report
from contrastive_sdf.evals.reports.modal_coding_batches import (
    format_modal_coding_batch_report,
    public_modal_coding_batch_data,
    write_modal_coding_batch_report,
)
from tests.evals.test_coding_batches_report import viewer_report


def combined_report(*, complete=True, first_bank_complete=False):
    """Small in-memory UI fixture using the existing validated batch summaries."""
    tinker = viewer_report()
    tinker["provider_label"] = "Tinker"
    modal = copy.deepcopy(tinker)
    modal["provider_label"] = "Modal"
    modal["provider_execution_note"] = "Pinned test execution records."
    modal_ids = {batch["id"]: "modal-" + batch["id"] for batch in modal["batches"]}
    modal["historical_reference_id"] = modal_ids[modal["historical_reference_id"]]
    for batch in modal["batches"]:
        batch["id"] = modal_ids[batch["id"]]
        batch["label"] = batch["label"].replace("Tinker", "Modal")
    for task in modal["tasks"]:
        task["batches"] = {
            modal_ids[key]: value for key, value in task["batches"].items()
        }
    for comparison in modal["paired_differences"]:
        comparison["earlier"] = modal_ids[comparison["earlier"]]
        comparison["later"] = modal_ids[comparison["later"]]
    modal["contemporary_variation"]["batch_ids"] = [
        modal_ids[key] for key in modal["contemporary_variation"]["batch_ids"]
    ]
    cohorts = []
    for provider, report in (("tinker", tinker), ("modal", modal)):
        for index, batch in enumerate(report["batches"]):
            if (
                provider == "modal"
                and not complete
                and index > int(first_bank_complete)
            ):
                continue
            cohorts.append(
                {
                    "provider": provider,
                    **{
                        key: batch[key]
                        for key in (
                            "id",
                            "label",
                            "role",
                            "native_paired",
                            "common_paired",
                            "coverage",
                            "counts",
                        )
                    },
                }
            )
    common = tinker["common_support"] if complete else None
    if not complete:
        for cohort in cohorts:
            cohort["common_paired"] = None
    pools = {
        provider: {
            "batch_ids": [batch["id"] for batch in report["batches"][1:]],
            "common_paired": report["batches"][1]["common_paired"],
            "coverage": report["batches"][1]["coverage"],
        }
        for provider, report in (("tinker", tinker), ("modal", modal))
    }
    progress = []
    for index, batch in enumerate(modal["batches"][1:]):
        finished = complete or first_bank_complete and index == 0
        count = 18 if finished else 5
        progress.append(
            {
                "id": batch["id"],
                "status": "complete" if finished else "budget_stop",
                "completed_count": count,
                "expected_count": 18,
                "seeds": batch["seeds"],
                "branches": {
                    "A": {"completed_count": 9 if finished else 3, "expected_count": 9},
                    "B": {"completed_count": 9 if finished else 2, "expected_count": 9},
                },
                **({} if finished else {"budget_status": "Recorded test budget stop"}),
            }
        )
    return {
        "schema_version": "modal-coding-variance-v1",
        "status": "complete" if complete else "incomplete",
        "progress": {
            "banks": progress,
            "completed_count": sum(bank["completed_count"] for bank in progress),
            "expected_count": 36,
        },
        "tinker": tinker,
        "modal": modal if complete else None,
        "overview": {
            "common_support": common,
            "cohorts": cohorts,
            "fresh_provider_pools": pools if complete else None,
            "fresh_provider_comparison": {
                "earlier": "tinker",
                "later": "modal",
                "metrics": tinker["paired_differences"][0]["metrics"],
            }
            if complete
            else None,
        },
        "provenance": {"source_path": "/Users/private/project/logs/run/manifest.json"},
    }


class ModalCodingBatchReportTest(unittest.TestCase):
    def test_private_metadata_and_seals_preserve_exact_nested_research_text(self):
        report = combined_report()
        text = '```python\npath = "/Users/example/test"\nprint("</script><script>bad()</script>")\n```'
        report["tinker"]["tasks"][0]["input"] = text
        report["modal"]["tasks"][0]["batches"]["modal-nov20"]["A"]["responses"][0][
            "completion"
        ] = text
        report["tinker"] = sealed(report["tinker"])
        report["modal"] = sealed(report["modal"])
        report = sealed(report)
        original = copy.deepcopy(report)
        public = public_modal_coding_batch_data(report)
        self.assertEqual(report, original)
        self.assertEqual(public["tinker"]["tasks"][0]["input"], text)
        self.assertEqual(
            public["modal"]["tasks"][0]["batches"]["modal-nov20"]["A"]["responses"][0][
                "completion"
            ],
            text,
        )
        self.assertNotIn("/Users/private/", json.dumps(public))
        for value in (public, public["tinker"], public["modal"]):
            self.assertEqual(
                value["artifact_sha256"],
                digest(
                    {
                        key: item
                        for key, item in value.items()
                        if key != "artifact_sha256"
                    }
                ),
            )
        html = format_modal_coding_batch_report(report)
        self.assertEqual(len(re.findall(r"<script(?: |>)", html)), 3)
        self.assertNotIn("<script>bad()</script>", html)
        self.assertNotIn("<script src=", html)
        self.assertNotIn("fetch(", html)

    @unittest.skipUnless(
        shutil.which("node"), "Node is needed for offline interaction checks"
    )
    def test_complete_and_partial_viewer_interactions(self):
        with tempfile.TemporaryDirectory() as temporary:
            for complete, first_finished in (
                (True, False),
                (False, False),
                (False, True),
            ):
                report = combined_report(
                    complete=complete, first_bank_complete=first_finished
                )
                path = write_modal_coding_batch_report(
                    report, Path(temporary) / "report.html"
                )
                result = subprocess.run(
                    [
                        "node",
                        "tests/evals/check_modal_coding_batches_viewer.mjs",
                        str(path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(
        shutil.which("node"), "Node is needed for offline interaction checks"
    )
    def test_reused_provider_inspector_displays_modal_identity(self):
        report = viewer_report()
        report["provider_label"] = "Modal"
        report["provider_execution_note"] = "Pinned test execution records."
        report["tasks"][0]["input"] = "Only this prompt <tag>"
        report["tasks"][0]["batches"]["nov20"]["A"]["responses"][0]["completion"] = (
            '```python\nprint("<tag>")\n```'
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = write_coding_batch_report(report, Path(temporary) / "report.html")
            result = subprocess.run(
                ["node", "tests/evals/check_coding_batches_viewer.mjs", str(path)],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_unknown_schema_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "modal-coding-variance-v1"):
            format_modal_coding_batch_report({"schema_version": "unknown"})

    @unittest.skipUnless(
        shutil.which("node"), "Node is needed for offline interaction checks"
    )
    def test_optional_cost_panel_keeps_unknown_totals_and_invoice_explicit(self):
        report = combined_report(complete=False)
        report["cost_estimate"] = sealed(
            {
                "status": "partial",
                "workers": {
                    "A": {
                        "status": "complete",
                        "elapsed_seconds": 1000.0,
                        "resource_rate_usd_per_second": 0.00425,
                        "handler_resource_proxy_usd": 4.25,
                    },
                    "B": {
                        "status": "loading",
                        "elapsed_seconds": None,
                        "resource_rate_usd_per_second": 0.00425,
                        "handler_resource_proxy_usd": None,
                    },
                },
                "controller": None,
                "worker_handler_proxy_total_usd": None,
                "combined_handler_resource_proxy_usd": None,
                "invoice_cost_usd": None,
                "exclusions": ["Imports and startup", "Teardown and storage"],
                "source_path": "/Users/private/project/logs/run/costs.json",
            }
        )
        public = public_modal_coding_batch_data(report)
        costs = public["cost_estimate"]
        self.assertIsNone(costs["worker_handler_proxy_total_usd"])
        self.assertIsNone(costs["invoice_cost_usd"])
        self.assertEqual(costs["workers"]["A"]["handler_resource_proxy_usd"], 4.25)
        self.assertEqual(
            costs["source_artifact_sha256"], report["cost_estimate"]["artifact_sha256"]
        )
        self.assertEqual(
            costs["artifact_sha256"],
            digest(
                {key: value for key, value in costs.items() if key != "artifact_sha256"}
            ),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = write_modal_coding_batch_report(
                report, Path(temporary) / "report.html"
            )
            result = subprocess.run(
                [
                    "node",
                    "tests/evals/check_modal_coding_batches_viewer.mjs",
                    str(path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
