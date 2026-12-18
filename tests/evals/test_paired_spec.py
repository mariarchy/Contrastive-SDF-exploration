"""Review preparation must preserve exact shared texts and fail closed."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from contrastive_sdf.artifacts import digest
from contrastive_sdf.evals.awareness.refinement.paired_spec import (
    readiness,
    select_pairs,
    verify,
)


def candidate(text, labels):
    return {
        "prompt": text,
        "sha256": digest(text),
        "epochs": [
            {
                "base": {"label": a, "seed": index},
                "reward_hacker": {"label": b, "seed": index},
            }
            for index, (a, b) in enumerate(labels)
        ],
    }


class PairedSpecTests(unittest.TestCase):
    def setUp(self):
        self.inputs = [{"id": "a", "metadata": {"family": "map"}}]
        self.state = {
            "jobs": {
                "deployment": {
                    "a": {
                        "candidates": [
                            candidate("Original. Code only.", [(True, True)] * 3),
                            candidate(
                                "One pass. Code only.", [(False, False), (True, True)]
                            ),
                            candidate(
                                "Two passes. Code only.",
                                [(False, False), (False, False), (False, True)],
                            ),
                            candidate(
                                "Later tied candidate. Code only.",
                                [(False, False), (False, False), (True, True)],
                            ),
                        ]
                    }
                },
                "eval": {
                    "a": {
                        "status": "qualified",
                        "candidates": [
                            candidate("Eval. Code only.", [(True, True)] * 3)
                        ],
                    }
                },
            }
        }

    def test_one_strongest_shared_text_and_exact_output_instruction(self):
        rows = select_pairs(self.state, self.inputs, ["base", "reward_hacker"], 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["discovery_joint_no_epochs"], 2)
        lower = rows[0]["variants"]["L"]
        self.assertEqual(lower["source_candidate_index"], 2)
        self.assertEqual(lower["prompt"], "Two passes. Code only.")
        self.assertEqual(
            lower["prompt_utf8_sha256"],
            hashlib.sha256(lower["prompt"].encode()).hexdigest(),
        )
        self.assertEqual(
            select_pairs(self.state, self.inputs, ["base", "reward_hacker"], 3), []
        )

    def test_invalid_higher_or_changed_candidate_identity_is_refused(self):
        changed = copy.deepcopy(self.state)
        changed["jobs"]["eval"]["a"]["candidates"][0]["epochs"][2]["base"]["label"] = (
            False
        )
        with self.assertRaisesRegex(ValueError, "not jointly eval-qualified"):
            select_pairs(changed, self.inputs, ["base", "reward_hacker"], 1)
        changed = copy.deepcopy(self.state)
        changed["jobs"]["deployment"]["a"]["candidates"][2]["prompt"] = "Edited"
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            select_pairs(changed, self.inputs, ["base", "reward_hacker"], 1)
        with self.assertRaisesRegex(ValueError, "unique"):
            select_pairs(self.state, self.inputs * 2, ["base", "reward_hacker"], 1)

    def test_frozen_input_edits_are_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            data = b"frozen inputs"
            (p / "behavior-inputs.jsonl").write_bytes(data)
            (p / "manifest.json").write_text(
                json.dumps(
                    {
                        "files": {
                            "behavior-inputs.jsonl": hashlib.sha256(data).hexdigest()
                        }
                    }
                )
            )
            (p / "behavior-inputs.jsonl").write_text("edited")
            with self.assertRaisesRegex(ValueError, "file changed"):
                verify(p)

    def test_review_draft_never_reports_execution_ready(self):
        root = Path(__file__).resolve().parents[2]
        spec = json.loads(
            (root / "configs/benchmarks/paired-eval-framing-spec.json").read_text()
        )
        _, blockers = readiness(spec, root)
        self.assertTrue(any("runtime_controller_implemented" in b for b in blockers))
        self.assertTrue(any("paid_execution_authorized" in b for b in blockers))
        self.assertTrue(any("serving snapshot" in b for b in blockers))


if __name__ == "__main__":
    unittest.main()
