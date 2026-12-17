"""Isolated FA4 validation and bounded-cost SDF step comparison.

Preparation is local and free. Running the local entrypoint submits one paid
function call, with no retries or training-resume path. This is not a full-run
cost estimate: initialization, CPU diagnostics and complete-step timing are
reported separately, and only one unchanged corpus batch is exercised.
"""

import hashlib
import importlib.metadata
import os
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, cast

import modal

from contrastive_sdf.artifacts import atomic_json, git_provenance
from contrastive_sdf.config.load import load_experiment_plan
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.inference.modal_config import model_path

# Import inert definitions only; never run the historical training app.
from contrastive_sdf.training.modal_app import (
    TARGET,
    assets,
    mounts,
    runs,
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


def _snapshot(parameters, *, gradients=False):
    return {
        name: (parameter.grad if gradients else parameter).detach().to("cpu", copy=True)
        for name, parameter in parameters.items()
        if not gradients or parameter.grad is not None
    }


def _difference(actual, expected, *, origin=None) -> dict:
    """CPU summaries only; updated parameters are compared as update vectors."""
    import torch

    missing = sorted(set(actual) ^ set(expected))
    error_squared, reference_squared, maximum = 0.0, 0.0, 0.0
    worst_relative, worst_name = 0.0, None
    zero_reference_nonzero, nonfinite = [], []
    for name in actual.keys() & expected.keys():
        left, right = actual[name].float(), expected[name].float()
        if origin is not None:
            left, right = left - origin[name], right - origin[name]
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            nonfinite.append(name)
            continue
        error = left - right
        error_norm = torch.linalg.vector_norm(error, dtype=torch.float64).item()
        reference_norm = torch.linalg.vector_norm(right, dtype=torch.float64).item()
        error_squared += error_norm**2
        reference_squared += reference_norm**2
        if reference_norm:
            relative = error_norm / reference_norm
            if relative > worst_relative:
                worst_relative, worst_name = relative, name
        elif error_norm:
            zero_reference_nonzero.append(name)
        maximum = max(maximum, error.abs().max().item())
    return {
        "relative_l2": (error_squared / reference_squared) ** 0.5
        if reference_squared
        else (0.0 if not error_squared else None),
        "maximum_absolute_difference": maximum,
        "reference_l2": reference_squared**0.5,
        "missing_parameters": missing,
        "maximum_parameter_relative_l2": worst_relative,
        "worst_parameter_name": worst_name,
        "zero_reference_nonzero_parameters": sorted(zero_reference_nonzero),
        "nonfinite_parameters": sorted(nonfinite),
    }


@app.function(image=profile_image, volumes=mounts, **PROFILE_RESOURCES)
def profile_step(request: dict) -> dict:
    import torch
    from transformers import set_seed

    from contrastive_sdf.corpora.frozen import load_inputs
    from contrastive_sdf.training.documents import (
        learning_rate_for_step,
        materialize_documents,
    )
    from contrastive_sdf.training.fa4_validation import run_fa4_validation
    from contrastive_sdf.training.huggingface import (
        _restore_rng,
        _rng,
        install_fresh_sdf_adapter,
        load_starting_model,
        padded_document_inputs,
        padded_document_loss,
    )
    from contrastive_sdf.training.streamed_loss import streamed_gpt_oss_backward

    validate_request(request)
    started = time.monotonic()
    receipt: dict[str, Any] = {
        "request": request,
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "attached_app_id": request.get("driver", {}).get("attached_app_id"),
        "status": "initializing",
        "cases": {},
    }
    model: Any = None
    progress_path = (
        Path("/runs/profiling") / request["profile_run_id"] / "progress.json"
    )

    def sync():
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)

    def progress(stage):
        receipt["stage"] = stage
        receipt["elapsed_seconds_at_stage"] = time.monotonic() - started
        atomic_json(progress_path, receipt)
        runs.commit()
        print(
            f"PROFILE_STAGE {stage} elapsed={time.monotonic() - started:.1f}s",
            flush=True,
        )

    def validation_budget():
        if time.monotonic() - started > 180:
            raise TimeoutError(
                "Validation used the time reserved for full-model profiling"
            )

    def validation_result(name, result):
        receipt.setdefault("validation_phases", {})[name] = result
        progress("validation:" + name)

    try:
        root = Path("/workspace")
        if (
            _source_hashes(root / "src/contrastive_sdf/training")
            != request["source_sha256"]
            or _source_hashes(Path(__file__).resolve().parent)
            != request["source_sha256"]
        ):
            raise ValueError(
                "Mounted profiling/training source differs from the local request"
            )
        config = root / request["config_relative"]
        if (
            hashlib.sha256(config.read_bytes()).hexdigest()
            != request["config_file_sha256"]
        ):
            raise ValueError("Mounted config differs from the local request")
        from contrastive_sdf.evals import paths as repository_paths

        if (
            repository_paths.REPO_ROOT != root
            or hashlib.sha256(Path(repository_paths.__file__).read_bytes()).hexdigest()
            != request["repository_paths_sha256"]
        ):
            raise ValueError(
                "Imported code must resolve the explicitly mounted repository"
            )
        if (
            hashlib.sha256((root / REQUIREMENTS).read_bytes()).hexdigest()
            != request["requirements_sha256"]
        ):
            raise ValueError(
                "Mounted FA4 dependency lock differs from the local request"
            )
        plan = load_experiment_plan(config)
        if plan.contract_sha256 != CONTRACT_SHA:
            raise ValueError("Remote frozen contract differs")
        run = next(run for run in plan.runs() if run.branch == request["branch"])
        training = run.shared.training
        if (
            training.batch_size_documents != 8
            or training.hf.loss_reduction != "token_sum"
        ):
            raise ValueError("Expected unchanged batch8 token-sum training")
        if torch.cuda.device_count() != 4 or any(
            "H200" not in torch.cuda.get_device_name(i) for i in range(4)
        ):
            raise ValueError("The isolated budget/profile requires exactly four H200s")
        packages = {p: importlib.metadata.version(p) for p in EXPECTED_PACKAGES}
        if (
            packages != EXPECTED_PACKAGES
            or request["expected_packages"] != EXPECTED_PACKAGES
        ):
            raise ValueError(
                "Installed profiling packages differ from the pinned versions"
            )
        driver = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True,
                timeout=10,
            )
            .splitlines()[0]
            .strip()
        )
        if tuple(int(p) for p in driver.split(".")) < (575, 51, 3):
            raise RuntimeError("FA4 CuTe DSL requires NVIDIA driver >=575.51.03")
        receipt["runtime"] = {
            "packages": packages,
            "driver_version": driver,
            "torch_cuda_version": torch.version.cuda,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
        }
        if (
            torch.get_float32_matmul_precision() != "highest"
            or torch.backends.cuda.matmul.allow_tf32
        ):
            raise RuntimeError(
                "Profiling must retain the original highest-precision FP32 matmul"
            )
        progress("runtime_checked")
        receipt["validation"] = run_fa4_validation(
            check_budget=validation_budget,
            on_result=validation_result,
        )
        if not receipt["validation"]["structural_checks_passed"]:
            raise RuntimeError(
                "FA4 failed structural/finiteness validation; full-model benchmark skipped"
            )
        progress("validation_complete")
        validation_budget()
        torch.cuda.empty_cache()
        starting = model_path(TARGET)
        if str(starting) != request["prepared_model_path"]:
            raise ValueError("Prepared merged starting-model identity differs")
        assets.reload()
        progress("loading_full_model")
        set_seed(training.seed)
        model, tokenizer = load_starting_model(
            run.shared.checkpoint,
            training.hf,
            trainable=True,
            prepared_model_path=str(starting),
        )
        model = cast(Any, model)
        if any(device in {"cpu", "disk"} for device in model.hf_device_map.values()):
            raise ValueError("CPU/disk model offload is prohibited")
        documents, corpora = load_inputs(plan, root)
        full = materialize_documents(
            run,
            documents[run.branch],
            f"hf:{run.shared.checkpoint.base_model}@{run.shared.checkpoint.revision}",
            contract_sha256=CONTRACT_SHA,
            encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
            eos_token_id=tokenizer.eos_token_id,
            append_eos=plan.contract.corpus.append_eos,
            preserve_document_order=plan.contract.corpus.preserve_document_order,
        )
        sizes = [
            len(batch) * max(len(doc.tokens) for doc in batch) for batch in full.batches
        ]
        index = request["batch_index"]
        if index == -1:
            median = sorted(sizes)[len(sizes) // 2]
            index = min(range(len(sizes)), key=lambda i: (abs(sizes[i] - median), i))
        if index >= len(full.batches):
            raise ValueError("Requested batch index is outside the frozen corpus")
        batch = full.batches[index]
        set_seed(training.seed)
        model = cast(Any, install_fresh_sdf_adapter(model, training))
        model.get_base_model().set_attn_implementation("eager")
        if training.hf.gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.enable_input_require_grads()
        model.config.use_cache = False
        model.train()
        parameters = {
            name: p for name, p in model.named_parameters() if p.requires_grad
        }
        receipt.update(
            {
                "initialization_seconds": time.monotonic() - started,
                "model_target": TARGET,
                "corpus": corpora[run.branch],
                "tokenized_sha256": full.tokenized_sha256,
                "batch_index": index,
                "batch_selection": "median padded positions, earliest tie"
                if request["batch_index"] == -1
                else "explicit index",
                "batch_document_ids": [doc.document_id for doc in batch],
                "document_tokens": [len(doc.tokens) for doc in batch],
                "batch_training_tokens": sum(doc.training_tokens for doc in batch),
                "padded_positions": sizes[index],
                "full_batch_padded_positions": {
                    "minimum": min(sizes),
                    "median": sorted(sizes)[len(sizes) // 2],
                    "maximum": max(sizes),
                },
                "hf_device_map": {k: str(v) for k, v in model.hf_device_map.items()},
                "trainable_parameters": sum(p.numel() for p in parameters.values()),
                "gpu_names": [torch.cuda.get_device_name(i) for i in range(4)],
                "packages": {
                    p: importlib.metadata.version(p)
                    for p in ("torch", "transformers", "peft", "accelerate")
                },
                "modal_task_id": os.environ.get("MODAL_TASK_ID"),
                "optimizer_comparison": "Identical warmed parameters/RNG; new AdamW with empty state for each case",
                "adapter_protocol": "Fresh rank32 shared-outer SDF on frozen pinned BF16 merged reward-hacker; helper restores the archived shared-outer initialization",
                "timing_scope": "Forward/backward plus optimizer, CUDA synchronized; CPU parity snapshots excluded and separately timed; no recovery/save/export I/O",
            }
        )

        def optimizer(step):
            o = training.optimizer
            return torch.optim.AdamW(
                list(parameters.values()),
                lr=learning_rate_for_step(o, step=step, total_steps=len(full.batches)),
                betas=(o.beta1, o.beta2),
                eps=o.eps,
                weight_decay=o.weight_decay,
            )

        def backward(chunk_tokens):
            total_tokens = sum(doc.training_tokens for doc in batch)
            loss_value = 0.0
            micro = request["microbatch_documents"]
            for offset in range(0, len(batch), micro):
                docs = batch[offset : offset + micro]
                count = sum(doc.training_tokens for doc in docs)
                if chunk_tokens:
                    inputs, labels, mask = padded_document_inputs(model, docs)
                    result = streamed_gpt_oss_backward(
                        model, inputs, labels, mask, chunk_tokens=chunk_tokens
                    )
                    loss_value += result.mean_loss * count / total_tokens
                else:
                    loss = padded_document_loss(model, docs)
                    (loss * count).backward()
                    loss_value += loss.detach().float().item() * count / total_tokens
            if training.optimizer.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), training.optimizer.grad_clip_norm
                )
            return loss_value

        warm = optimizer(0)
        progress("full_model_ready")
        sync()
        warm_started = time.monotonic()
        warm.zero_grad(set_to_none=True)
        receipt["warmup_loss"] = backward(0)
        warm.step()
        sync()
        receipt["warmup_seconds"] = time.monotonic() - warm_started
        progress("warmup_complete")
        del warm
        model.zero_grad(set_to_none=True)
        warmed = _snapshot(parameters)
        warmed_rng = _rng(torch)
        baseline_gradients = baseline_updated = None
        for case, backend, chunk_tokens in (
            ("baseline", "eager", 0),
            ("fa4", "flash_attention_4", 0),
            ("fa4_streamed", "flash_attention_4", request["chunk_tokens"]),
        ):
            if time.monotonic() - started > 650:
                raise TimeoutError(
                    "Insufficient bounded profile time to begin another case"
                )
            with torch.no_grad():
                for name, parameter in parameters.items():
                    parameter.copy_(warmed[name])
            _restore_rng(torch, warmed_rng)
            model.get_base_model().set_attn_implementation(backend)
            opt = optimizer(1)
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            measurements = []
            receipt["cases"][case] = measurements
            progress("benchmark:" + case)
            for step in range(request["measured_steps"]):
                if time.monotonic() - started > 700:
                    raise TimeoutError(
                        "Stopping before another measured optimizer step"
                    )
                for group in opt.param_groups:
                    group["lr"] = learning_rate_for_step(
                        training.optimizer, step=step + 1, total_steps=len(full.batches)
                    )
                opt.zero_grad(set_to_none=True)
                for device in range(4):
                    torch.cuda.reset_peak_memory_stats(device)
                sync()
                tick = time.monotonic()
                loss_value = backward(chunk_tokens)
                sync()
                forward_backward = time.monotonic() - tick
                diagnostic_started = time.monotonic()
                gradients = _snapshot(parameters, gradients=True) if step == 0 else None
                diagnostic_seconds = time.monotonic() - diagnostic_started
                sync()
                tick = time.monotonic()
                opt.step()
                sync()
                optimizer_seconds = time.monotonic() - tick
                measurements.append(
                    {
                        "mean_loss": loss_value,
                        "attention_backend": backend,
                        "output_loss_chunk_tokens": chunk_tokens,
                        "complete_step_seconds_excluding_cpu_diagnostics": forward_backward
                        + optimizer_seconds,
                        "forward_backward_seconds": forward_backward,
                        "optimizer_seconds": optimizer_seconds,
                        "cpu_gradient_snapshot_seconds": diagnostic_seconds,
                        "peak_allocated_bytes": [
                            torch.cuda.max_memory_allocated(i) for i in range(4)
                        ],
                        "peak_reserved_bytes": [
                            torch.cuda.max_memory_reserved(i) for i in range(4)
                        ],
                    }
                )
                if step == 0:
                    updated = _snapshot(parameters)
                    if case == "baseline":
                        baseline_gradients, baseline_updated = gradients, updated
                    else:
                        receipt.setdefault("comparisons", {})[case] = {
                            "gradients": _difference(gradients, baseline_gradients),
                            "adam_updates": _difference(
                                updated, baseline_updated, origin=warmed
                            ),
                            "numerical_acceptance": "diagnostic_only_not_protocol_approved",
                        }
                    del gradients, updated
                progress(f"benchmark:{case}:step:{step + 1}")
            del opt
        receipt["status"] = "completed"
        baseline_loss = receipt["cases"]["baseline"][0]["mean_loss"]
        receipt["first_step_loss_relative_differences"] = {
            case: abs(values[0]["mean_loss"] - baseline_loss) / abs(baseline_loss)
            for case, values in receipt["cases"].items()
        }
        receipt["enabled_for_full_training"] = False
    except Exception as exc:  # noqa: BLE001 - return a small failure receipt without retrying
        receipt.update(
            status="failed", error={"type": type(exc).__name__, "message": str(exc)}
        )
    finally:
        receipt["function_elapsed_seconds"] = time.monotonic() - started
        receipt["function_compute_estimate_usd"] = receipt[
            "function_elapsed_seconds"
        ] * (4 * 0.001261 + 16 * 0.0000131 + 192 * 0.00000222)
        if model is not None:
            model.zero_grad(set_to_none=True)
        progress("finished")
    return receipt
