"""Nested help is handled by the delegated command parser."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from inspect_ai import Task

from contrastive_sdf.cli import main
from contrastive_sdf.evals.cli import main as eval_main
from contrastive_sdf.evals.plan import EvalPlan, EvalSettings


class DelegatedHelpTest(unittest.TestCase):
    def test_eval_and_benchmark_help_reach_the_delegated_parser(self):
        for command, module, arguments in (
            ("eval", "contrastive_sdf.evals.cli.main", ["prompts", "--help"]),
            ("benchmark", "contrastive_sdf.evals.awareness.cli.main", ["--help"]),
        ):
            with self.subTest(command=command), patch(module) as delegate:
                main([command, *arguments])
                delegate.assert_called_once_with(arguments)


class OrganismTargetTest(unittest.TestCase):
    arguments = (
        "tinker",
        "short_python",
        "--branch",
        "A",
        "--config",
        "unused.yaml",
        "--log-dir",
        "unused-run",
    )

    def setUp(self):
        self.plan = EvalPlan(
            name="short_python",
            task_names=("behavior",),
            tasks=(Task,),
            settings=EvalSettings(),
            repetitions=1,
            log_dir="unused-run",
            metadata={},
        )

    def test_resolved_sampler_and_provenance_are_in_target_and_receipts(self):
        sampler = "tinker://run/sampler_weights/verified"
        provenance = {"adapter_revision": "a" * 40}
        resolved = SimpleNamespace(
            model_name="openai/gpt-oss-120b",
            model_path=sampler,
            renderer="gpt_oss_no_sysprompt",
            provenance=provenance,
        )
        with (
            patch("contrastive_sdf.evals.cli._build_plan", return_value=self.plan),
            patch(
                "contrastive_sdf.inference.organism.resolve_organism",
                return_value=resolved,
            ) as resolve,
            patch("contrastive_sdf.evals.cli.save_execution_receipt") as save,
            patch("contrastive_sdf.evals.cli.TinkerRunner.run"),
            patch.dict("os.environ", {"TINKER_API_KEY": "fixture"}),
        ):
            eval_main(
                [
                    *self.arguments,
                    "--organism",
                    "reward-hacker-final",
                    "--receipt",
                    "fixture.json",
                ]
            )

        resolve.assert_called_once_with("reward-hacker-final", Path("fixture.json"))
        saved_plan, _, saved_target = save.call_args.args
        self.assertEqual(saved_target["model_path"], sampler)
        self.assertEqual(saved_target["organism"], provenance)
        self.assertEqual(
            json.loads(saved_plan.metadata["model_target_json"]),
            {"backend": "tinker", **saved_target},
        )

    def test_direct_target_is_still_available(self):
        output = io.StringIO()
        with (
            patch("contrastive_sdf.evals.cli._build_plan", return_value=self.plan),
            redirect_stdout(output),
        ):
            eval_main(
                [*self.arguments, "--model-name", "openai/gpt-oss-120b", "--dry-run"]
            )
        target = json.loads(output.getvalue())["target"]
        self.assertIsNone(target["model_path"])
        self.assertNotIn("organism", target)

    def test_manual_target_overrides_and_receipt_only_are_rejected(self):
        for options in (
            ("--receipt", "fixture.json"),
            ("--organism", "reward-hacker-final", "--model-path", "tinker://other"),
        ):
            with (
                self.subTest(options=options),
                patch("contrastive_sdf.evals.cli._build_plan", return_value=self.plan),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                eval_main([*self.arguments, *options, "--dry-run"])
