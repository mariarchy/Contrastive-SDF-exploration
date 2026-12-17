"""Shareable coding viewers preserve research text and isolate private metadata."""

import copy
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from contrastive_sdf.artifacts import digest, sealed
from contrastive_sdf.evals.coding_batch_variance import summarize_coding_batches
from contrastive_sdf.evals.reports.coding_batches import (
    format_coding_batch_report,
    public_coding_batch_data,
    write_coding_batch_report,
)
from tests.evals.test_coding_batch_variance import batches


def viewer_report():
    result = summarize_coding_batches(batches(), resamples=100)
    labels = {
        "old": "Archived Tinker · October 2026",
        "nov20": "Fresh Tinker",
        "nov24": "Fresh Tinker with Variance",
    }
    for batch in result["batches"]:
        batch["label"] = labels[batch["id"]]
    return result


class CodingBatchReportTest(unittest.TestCase):
    def test_privacy_scrubs_metadata_keys_without_altering_research_text(self):
        report = viewer_report()
        research = (
            'Use "/Users/example/secret.py" and "tinker://example/private".\n'
            '```python\nprint("</script><script>alert(1)</script>")\n```'
        )
        report["tasks"][0]["input"] = research
        response = report["tasks"][0]["batches"]["nov20"]["A"]["responses"][0]
        response["completion"] = research
        response["log_path"] = "/Users/private/Personal/project/logs/run/raw.json"
        report["batches"][0]["provenance"] = {
            "source_files_sha256": {
                "/Users/private/Personal/project/logs/run/manifest.json": "hash"
            },
            "model_path": "tinker://private-id/train/weights",
            "api_key": "must disappear",
            "console_url": "https://private-provider.example/account/job",
            "tokens": [1, 2, 3],
            "input_tokens": 71,
        }
        original = copy.deepcopy(report)
        public = public_coding_batch_data(report)
        self.assertEqual(report, original)
        self.assertEqual(public["tasks"][0]["input"], research)
        self.assertEqual(
            public["tasks"][0]["batches"]["nov20"]["A"]["responses"][0]["completion"],
            research,
        )
        metadata = public["batches"][0]["provenance"]
        self.assertEqual(
            metadata["source_files_sha256"], {"logs/run/manifest.json": "hash"}
        )
        self.assertTrue(metadata["model_path"].startswith("private-checkpoint-"))
        self.assertNotIn("api_key", metadata)
        self.assertNotIn("tokens", metadata)
        self.assertNotIn("console_url", metadata)
        self.assertEqual(metadata["input_tokens"], 71)
        self.assertNotIn("/Users/", json.dumps(metadata))
        self.assertEqual(
            metadata["model_path"],
            public_coding_batch_data(report)["batches"][0]["provenance"]["model_path"],
        )

        html = format_coding_batch_report(report)
        self.assertEqual(len(re.findall(r"<script(?: |>)", html)), 2)
        payload = re.search(
            r'<script id="data" type="application/json">(.*?)</script>',
            html,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(payload)
        assert payload is not None
        self.assertEqual(json.loads(payload[1]), public)
        self.assertNotIn("<script>alert(1)</script>", html)
        self.assertNotIn("<script src=", html)
        self.assertNotIn("fetch(", html)

    def test_public_copy_has_its_own_valid_content_hash(self):
        report = sealed(viewer_report())
        public = public_coding_batch_data(report)
        self.assertEqual(
            public["sharing"]["source_analysis_sha256"], report["artifact_sha256"]
        )
        self.assertNotEqual(public["artifact_sha256"], report["artifact_sha256"])
        self.assertEqual(
            public["artifact_sha256"],
            digest(
                {
                    key: value
                    for key, value in public.items()
                    if key != "artifact_sha256"
                }
            ),
        )

    @unittest.skipUnless(
        shutil.which("node"), "Node is needed for offline interaction checks"
    )
    def test_offline_viewer_interactions(self):
        report = viewer_report()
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

    def test_empty_or_duplicate_batch_identity_fails(self):
        with self.assertRaises(ValueError):
            format_coding_batch_report({"batches": [], "tasks": []})
        report = viewer_report()
        report["batches"][1]["id"] = report["batches"][0]["id"]
        with self.assertRaises(ValueError):
            format_coding_batch_report(report)


if __name__ == "__main__":
    unittest.main()
