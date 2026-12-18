"""Build a portable variance report from completed Tinker coding batches."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from contrastive_sdf.artifacts import (
    atomic_json,
    git_provenance,
    sealed,
    source_snapshot,
)
from contrastive_sdf.evals.coding_batch_variance import analyze_coding_batches
from contrastive_sdf.evals.collect import sha
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.evals.reports.coding_batches import write_coding_batch_report


def build_report(source, batches, output, *, resamples=10_000, seed=0):
    """Rebuild offline; sampling belongs to the separate replay workflow."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    analysis = sealed(
        analyze_coding_batches(
            Path(source),
            [Path(batch) for batch in batches],
            resamples=resamples,
            seed=seed,
        )
    )
    atomic_json(output / "analysis.json", analysis)
    viewer = write_coding_batch_report(analysis, output / "report.html")
    manifest = sealed(
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_directory": str(Path(source).resolve()),
            "batch_directories": [str(Path(batch).resolve()) for batch in batches],
            "bootstrap": {"resamples": resamples, "seed": seed},
            "analysis_sha256": sha(output / "analysis.json"),
            "viewer_sha256": sha(viewer),
            "source_sha256": source_snapshot(REPO_ROOT, output / "source.tar.gz"),
            "git": git_provenance(REPO_ROOT),
            "provider_calls_performed": False,
        }
    )
    atomic_json(output / "manifest.json", manifest)
    return {"viewer": str(viewer), "analysis": str(output / "analysis.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--batches", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(
        json.dumps(
            build_report(
                args.source,
                args.batches,
                args.output,
                resamples=args.resamples,
                seed=args.seed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
