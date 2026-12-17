"""Isolated FA4 validation and bounded-cost SDF step comparison.

Preparation is local and free. Running the local entrypoint submits one paid
function call, with no retries or training-resume path. This is not a full-run
cost estimate: initialization, CPU diagnostics and complete-step timing are
reported separately, and only one unchanged corpus batch is exercised.
"""

import hashlib
import uuid
from pathlib import Path
from typing import Any

import modal

from contrastive_sdf.artifacts import git_provenance
from contrastive_sdf.config.load import load_experiment_plan
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.inference.modal_config import model_path

# Import inert definitions only; never run the historical training app.
from contrastive_sdf.training.modal_app import (
    TARGET,
    training_base_image,
    with_training_files,
)

CONFIG = "configs/frozen/reward-hacker-final-sdf-modal-v2.yaml"
CONTRACT_SHA = "ff5611e3a6604b5fde16f1e56b539cf5ce9578ffce98afa6f192e6a682c28365"
PROFILE_RESOURCES: dict[str, Any] = {
    "gpu": "H200:4",
    "cpu": (16, 16),
    "memory": (196608, 196608),
    "max_containers": 1,
    "retries": 0,
    "timeout": 750,
    "startup_timeout": 60,
    "scaledown_window": 2,
    "single_use_containers": True,
}
SOURCE_FILES = (
    "cost_profile.py",
    "huggingface.py",
    "shared_outer.py",
    "streamed_loss.py",
    "modal_support.py",
    "modal_app.py",
    "fa4_validation.py",
)
REQUIREMENTS = "configs/benchmarks/fa4-profile-requirements.txt"
EXPECTED_PACKAGES = {
    "torch": "2.10.0",
    "transformers": "5.5.4",
    "peft": "0.20.0",
    "accelerate": "1.14.0",
    "flash-attn-4": "4.0.0b39",
    "nvidia-cutlass-dsl": "4.7.0",
    "quack-kernels": "0.6.5",
    "apache-tvm-ffi": "0.1.16",
    "torch-c-dlpack-ext": "0.1.5",
}
profile_image = with_training_files(
    training_base_image.uv_pip_install(
        requirements=[str(REPO_ROOT / REQUIREMENTS)],
        extra_options="--require-hashes --only-binary :all:",
    )
)
app = modal.App("contrastive-sdf-isolated-cost-profile")


def nominal_compute_ceiling_usd() -> float:
    """Saved Nov6 rates, all configured startup/task/scale-down seconds billed.

    This excludes storage, image building and changes to provider billing; it is
    a resource-time bound, not an enforceable provider billing guarantee.
    """
    seconds = sum(
        PROFILE_RESOURCES[key]
        for key in ("timeout", "startup_timeout", "scaledown_window")
    )
    return seconds * (4 * 0.001261 + 16 * 0.0000131 + 192 * 0.00000222)


def validate_request(request: dict) -> None:
    if (
        request.get("config_relative") != CONFIG
        or request.get("contract_sha256") != CONTRACT_SHA
    ):
        raise ValueError("Profiling requires the exact frozen v2 contract")
    if request.get("branch") not in {"A", "B"}:
        raise ValueError("Branch must be A or B")
    if type(request.get("batch_index")) is not int or request["batch_index"] < -1:
        raise ValueError("Batch index must be -1 (median padding) or nonnegative")
    if type(request.get("microbatch_documents")) is not int or request[
        "microbatch_documents"
    ] not in {1, 2, 4, 8}:
        raise ValueError("Microbatch must divide the unchanged eight-document batch")
    if type(request.get("measured_steps")) is not int or request[
        "measured_steps"
    ] not in {1, 2}:
        raise ValueError("At most two measured steps per case are permitted")
    if request.get("chunk_tokens") != 256:
        raise ValueError("This bounded comparison fixes streamed chunks at 256 tokens")
    if request.get("profile_kind") != "fa4-validation-v1":
        raise ValueError("Expected the FA4 validation and profiling protocol")
    run_id = request.get("profile_run_id")
    if (
        not isinstance(run_id, str)
        or not run_id.startswith("fa4-")
        or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in run_id)
    ):
        raise ValueError("A safe unique profiling run ID is required")


def prepare_request(
    *, branch="A", batch_index=-1, microbatch_documents=8, measured_steps=2
) -> dict:
    request = {
        "config_relative": CONFIG,
        "contract_sha256": CONTRACT_SHA,
        "branch": branch,
        "batch_index": batch_index,
        "microbatch_documents": microbatch_documents,
        "measured_steps": measured_steps,
        "chunk_tokens": 256,
        "profile_kind": "fa4-validation-v1",
        "profile_run_id": "fa4-" + uuid.uuid4().hex,
    }
    validate_request(request)
    plan = load_experiment_plan(REPO_ROOT / CONFIG)
    if plan.contract_sha256 != CONTRACT_SHA:
        raise ValueError("Local frozen contract has changed")
    return {
        **request,
        "prepared_model_path": str(model_path(TARGET)),
        "config_file_sha256": hashlib.sha256(
            (REPO_ROOT / CONFIG).read_bytes()
        ).hexdigest(),
        "source_sha256": _source_hashes(REPO_ROOT / "src/contrastive_sdf/training"),
        "requirements_sha256": hashlib.sha256(
            (REPO_ROOT / REQUIREMENTS).read_bytes()
        ).hexdigest(),
        "expected_packages": EXPECTED_PACKAGES,
        "repository_paths_sha256": hashlib.sha256(
            (REPO_ROOT / "src/contrastive_sdf/evals/paths.py").read_bytes()
        ).hexdigest(),
        "execution_code": git_provenance(REPO_ROOT),
        "nominal_compute_ceiling_usd": nominal_compute_ceiling_usd(),
        "scope": "FA4 CUDA diagnostics then one isolated frozen-corpus batch; no resume or saved weights/exports",
        "queue_wait_limit_seconds": None,
        "profiling_budget_usd": 6,
        "previous_attempt_reserve_usd": 0.90,
        "image_and_other_overhead_reserve_usd": 0.25,
    }


def _source_hashes(directory: Path) -> dict:
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in SOURCE_FILES
    }
