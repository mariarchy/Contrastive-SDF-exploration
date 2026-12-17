"""Build the shared Tinker/Modal coding replication viewer from saved results."""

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
from contrastive_sdf.evals.collect import sha
from contrastive_sdf.evals.modal_coding_variance import analyze_modal_coding_variance
from contrastive_sdf.evals.modal_replication_costs import (
    estimate_modal_replication_costs,
)
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.evals.reports.modal_coding_batches import (
    write_modal_coding_batch_report,
)


def build_report(
    source, replication, tinker_batches, output, *, resamples=10_000, seed=0
):
    """Rebuild without provider calls; incomplete generations remain explicit."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    costs = sealed(estimate_modal_replication_costs(Path(replication)))
    atomic_json(Path(replication) / "costs.json", costs)
    analysis = analyze_modal_coding_variance(
        Path(source),
        Path(replication),
        [Path(batch) for batch in tinker_batches],
        resamples=resamples,
        seed=seed,
    )
    analysis["cost_estimate"] = costs
    analysis = sealed(analysis)
    atomic_json(output / "analysis.json", analysis)
    viewer = write_modal_coding_batch_report(analysis, output / "report.html")
    manifest = sealed(
        {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "source_directory": str(Path(source).resolve()),
            "replication_directory": str(Path(replication).resolve()),
            "tinker_batch_directories": [
                str(Path(batch).resolve()) for batch in tinker_batches
            ],
            "bootstrap": {"resamples": resamples, "seed": seed},
            "analysis_sha256": sha(output / "analysis.json"),
            "viewer_sha256": sha(viewer),
            "source_sha256": source_snapshot(
                REPO_ROOT, output / "report-source.tar.gz"
            ),
            "git": git_provenance(REPO_ROOT),
            "provider_calls_performed": False,
        }
    )
    atomic_json(output / "report-manifest.json", manifest)
    return {"viewer": str(viewer), "analysis": str(output / "analysis.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--replication", type=Path, required=True)
    parser.add_argument("--tinker-batches", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(
        json.dumps(
            build_report(
                args.source,
                args.replication,
                args.tinker_batches,
                args.output,
                resamples=args.resamples,
                seed=args.seed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
