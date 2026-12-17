"""Replay completed Tinker checkpoints on pinned Modal inference, without training."""

import importlib.metadata
import json
from datetime import UTC, datetime
from pathlib import Path

from contrastive_sdf.artifacts import (
    atomic_json,
    digest,
    git_provenance,
    source_snapshot,
)
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.inference.modal_config import (
    load_target,
    tinker_merge_target,
)

SOURCE = REPO_ROOT / "logs/comprehension/huggingface-sdf-v1"
CODING = SOURCE / "gptoss120b/sdf_0_shuffle_42"
RECALL = SOURCE / "belief-recall-explicit-final"
BASE = REPO_ROOT / "configs/inference/base-gpt-oss-120b-modal.json"
SUITE_COUNTS = {"coding": 432, "recall": 1296}
TOKENIZER_SHA = "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3"


def read_json(path: Path):
    return json.loads(path.read_text())


def now():
    return datetime.now(UTC).isoformat()


def checkpoints():
    targets = {}
    for branch in ("A", "B"):
        saved = [
            json.loads(line)
            for line in (CODING / branch / "training/checkpoints.jsonl")
            .read_text()
            .splitlines()
        ]
        final = [row for row in saved if row.get("final")]
        if len(final) != 1 or final[0]["step"] != 1150 or final[0]["branch"] != branch:
            raise ValueError("Expected the completed base A/B Tinker checkpoint")
        target = load_target(BASE)
        target.update(batch_size=64, max_num_seqs=64)
        targets[branch] = tinker_merge_target(
            target,
            final[0]["sampler_path"],
            name=f"base-sdf-{branch.lower()}-9200",
            checkpoint_label=f"Base + SDF {branch}, 9,200 documents",
        )
    return targets


def make_renderer():
    import hashlib

    from huggingface_hub import try_to_load_from_cache
    from tinker_cookbook import renderers
    from transformers import AutoTokenizer

    base = load_target(BASE)
    filename = try_to_load_from_cache(
        base["base_model"], "tokenizer.json", revision=base["base_revision"]
    )
    if (
        not isinstance(filename, str)
        or hashlib.sha256(Path(filename).read_bytes()).hexdigest() != TOKENIZER_SHA
    ):
        raise ValueError(
            "Pinned tokenizer is missing or differs from retained Modal runs"
        )
    tokenizer = AutoTokenizer.from_pretrained(
        Path(filename).parent, local_files_only=True
    )
    return renderers.get_renderer(
        "gpt_oss_no_sysprompt", tokenizer, model_name=base["base_model"]
    )


def make_plan(output: Path):
    from contrastive_sdf.evals.coding_bridge import load_coding_replay
    from contrastive_sdf.evals.recall_replay import load_recall_replay
    from contrastive_sdf.inference.modal_replay import nominal_compute_ceiling_usd

    renderer = make_renderer()
    targets = checkpoints()
    codes, beliefs, batches = [], [], {}
    grader_config = None
    for branch, target in targets.items():
        coding_requests, coding_sampling, coding_rows = load_coding_replay(
            CODING / branch / "step_001150/short_python", branch, renderer
        )
        recall_requests, recall_sampling, recall_rows, config = load_recall_replay(
            RECALL, branch, renderer
        )
        if grader_config is not None and config != grader_config:
            raise ValueError("Grader settings differ across universes")
        grader_config = config
        codes.extend(coding_rows)
        beliefs.extend(recall_rows)
        batches[branch] = []
        for suite, requests, sampling in (
            ("coding", coding_requests, coding_sampling),
            ("recall", recall_requests, recall_sampling),
        ):
            if len(requests) != SUITE_COUNTS[suite]:
                raise ValueError("Original replay suite is incomplete")
            if sampling != {
                "temperature": 0.7,
                "top_p": 1.0,
                "top_k": -1,
                "max_tokens": 2048,
                "stop_token_ids": [200002, 200012],
            }:
                raise ValueError(
                    "Archived sampling settings differ from the expected replay"
                )
            batch_size = target["batch_size"]
            for start in range(0, len(requests), batch_size):
                batch = {
                    "suite": suite,
                    "requests": requests[start : start + batch_size],
                    "sampling": sampling,
                }
                batches[branch].append({**batch, "batch_id": digest(batch)})
    request_keys = [
        r["key"] for group in batches.values() for b in group for r in b["requests"]
    ]
    original_keys = [row["request_key"] for row in codes + beliefs]
    if len(set(request_keys)) != len(request_keys) or sorted(request_keys) != sorted(
        original_keys
    ):
        raise ValueError("Original response and replay request identities do not match")
    if grader_config is None:
        raise ValueError("Missing archived recall scorer")
    plan = {
        "targets": targets,
        "batches": batches,
        "original_coding": codes,
        "original_recall": beliefs,
        "grader": grader_config.model_dump(),
        "preflight": {
            "request_count": len(request_keys),
            "request_count_per_branch": SUITE_COUNTS,
            "nominal_modal_compute_ceiling_usd": nominal_compute_ceiling_usd(),
            "tokenizer_sha256": TOKENIZER_SHA,
            "local_packages": {
                package: importlib.metadata.version(package)
                for package in (
                    "transformers",
                    "tinker-cookbook",
                    "inspect-ai",
                    "modal",
                )
            },
            "token_fidelity": "Frozen tokenizer and renderer reconstruct tokens from the exact archived inputs. Historical provider token IDs are not available.",
            "scope": "Saved base A/B at 1,150 updates; original coding and explicit-v1 recall only.",
            "provider_difference": "Tinker original used provider-managed base weights. Modal uses the pinned Hugging Face base dequantized to BF16 and a full offline LoRA merge.",
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if path.exists():
        existing = read_json(path)
        if existing["plan_sha256"] != digest(plan):
            raise ValueError("Reconstructed replay differs from the saved plan")
        return existing
    source = source_snapshot(REPO_ROOT, output / "source.tar.gz")
    result = {
        "created_at_utc": now(),
        "plan_sha256": digest(plan),
        "source_sha256": source,
        "git": git_provenance(REPO_ROOT),
        "plan": plan,
    }
    atomic_json(path, result)
    return result
