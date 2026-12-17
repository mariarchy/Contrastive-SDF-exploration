"""Import a pinned PEFT LoRA and verify that Tinker can sample its weights."""

import fcntl
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from typing import Any

import httpx

from contrastive_sdf.artifacts import atomic_json, read_artifact, sealed

_WEIGHTS_FILE = "adapter_model.safetensors"


@dataclass(frozen=True)
class TinkerAdapterSpec:
    repo_id: str
    revision: str
    sha256: str
    base_model: str
    rank: int
    train_attn: bool
    train_mlp: bool
    train_unembed: bool
    size_bytes: int | None = None
    tensor_count: int | None = None
    subfolder: str | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[a-f0-9]{40}", self.revision):
            raise ValueError("revision must be a pinned Hugging Face commit SHA")
        if not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ValueError("sha256 must pin the full safetensors file")
        counts = (self.rank, self.size_bytes, self.tensor_count)
        if any(n is not None and n <= 0 for n in counts):
            raise ValueError("adapter rank, size and tensor count must be positive")

    def lora_config(self):
        from tinker.types import LoraConfig

        return LoraConfig(
            rank=self.rank,
            train_attn=self.train_attn,
            train_mlp=self.train_mlp,
            train_unembed=self.train_unembed,
        )


def prepare_adapter(
    spec: TinkerAdapterSpec,
    weights_path: Path | None = None,
    *,
    cache_dir: Path | None = None,
) -> Path:
    """Resolve the pinned file and verify it without loading tensor values into RAM."""
    from safetensors import safe_open

    if weights_path is None:
        from huggingface_hub import hf_hub_download

        weights_path = Path(
            hf_hub_download(
                spec.repo_id,
                _WEIGHTS_FILE,
                revision=spec.revision,
                subfolder=spec.subfolder,
                cache_dir=cache_dir,
            )
        )
    if spec.size_bytes is not None and weights_path.stat().st_size != spec.size_bytes:
        raise ValueError("adapter file size differs from the pinned file")
    with weights_path.open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != spec.sha256:
            raise ValueError("adapter SHA256 differs from the pinned file")
    with safe_open(weights_path, framework="pt", device="cpu") as weights:
        names = set(weights.keys())
        if not names or (
            spec.tensor_count is not None and len(names) != spec.tensor_count
        ):
            raise ValueError("adapter tensor count differs from the expected layout")
        for name in names:
            stem, separator, suffix = name.rpartition(".lora_")
            other = {"A.weight": "B.weight", "B.weight": "A.weight"}.get(suffix)
            if not separator or not other or f"{stem}.lora_{other}" not in names:
                raise ValueError(f"adapter tensor {name} is missing its LoRA factor")
            if weights.get_slice(name).get_dtype() != "F32":
                raise ValueError(f"adapter tensor {name} must use F32")
    return weights_path


@contextmanager
def _receipt(path: Path, identity: dict) -> Iterator[dict]:
    """Serialize local invocations so a retry cannot race another provider call."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"another process is using {path}") from None
        value = (
            read_artifact(path)
            if path.exists()
            else {"identity": identity, "created_at": datetime.now(UTC).isoformat()}
        )
        if value.get("identity") != identity:
            raise ValueError(f"existing receipt belongs to a different request: {path}")
        yield value


def _save(path: Path, value: dict) -> None:
    atomic_json(path, sealed({**value, "updated_at": datetime.now(UTC).isoformat()}))


def _require_checkpoint(path: str, kind: str) -> None:
    if not re.fullmatch(rf"tinker://[^/]+/{kind}/[^/]+", path):
        raise ValueError(f"expected a Tinker {kind} checkpoint path")


def upload_adapter(
    spec: TinkerAdapterSpec,
    weights_path: Path | None,
    rest_client: Any,
    receipt_path: Path,
    *,
    project_id: str | None = None,
) -> str:
    """Upload the verified file and register it as a weights-only checkpoint."""
    project_id = project_id or os.environ.get("TINKER_PROJECT_ID")
    identity = {"operation": "upload", "spec": asdict(spec), "project_id": project_id}
    with _receipt(receipt_path, identity) as receipt:
        if "external_path" in receipt:
            return receipt["external_path"]
        if "upload_id" not in receipt:
            weights_path = prepare_adapter(spec, weights_path)
            start_upload = getattr(rest_client, "external_weights_upload_start", None)
            if start_upload is None:
                raise RuntimeError(
                    "upgrade Tinker to the current SDK for external uploads"
                )
            upload = start_upload(
                base_model=spec.base_model,
                lora_config=spec.lora_config(),
                destination_project_id=project_id,
            ).result()
            if set(upload.urls) != {_WEIGHTS_FILE}:
                raise ValueError("unexpected file set in the Tinker upload request")
            try:
                upload.urls[_WEIGHTS_FILE].upload(weights_path)
            except (httpx.HTTPError, OSError, ValueError) as exc:
                # HTTP client errors can include the signed URL.
                raise RuntimeError(
                    f"Tinker signed file upload failed ({type(exc).__name__})"
                ) from None
            receipt.update(upload_id=upload.upload_id, sdk_version=version("tinker"))
            # The finish call can be retried with this ID even after a lost response.
            _save(receipt_path, receipt)
        checkpoint = rest_client.external_weights_upload_finish(
            receipt["upload_id"]
        ).result()
        _require_checkpoint(checkpoint.tinker_path, "external_weights")
        receipt["external_path"] = checkpoint.tinker_path
        _save(receipt_path, receipt)
        return checkpoint.tinker_path


def smoke_adapter(
    spec: TinkerAdapterSpec,
    external_path: str,
    service_client: Any,
    receipt_path: Path,
    prompt_token_ids: Sequence[int],
    *,
    seed: int,
    max_tokens: int,
    stop_token_ids: Sequence[int] = (),
) -> dict:
    """Save a sampler from the imported weights before any optimization step."""
    import tinker

    _require_checkpoint(external_path, "external_weights")
    if not prompt_token_ids or max_tokens <= 0:
        raise ValueError("smoke requires prompt tokens and a positive output limit")
    sampling = {
        "seed": seed,
        "max_tokens": max_tokens,
        "stop": list(stop_token_ids) or None,
        "temperature": 0.0,
        "top_p": 1.0,
    }
    identity = {
        "operation": "smoke",
        "spec": asdict(spec),
        "external_path": external_path,
        "prompt_tokens": list(prompt_token_ids),
        "sampling": sampling,
    }
    with _receipt(receipt_path, identity) as receipt:
        if receipt.get("output_tokens"):
            return receipt
        if "sampler_path" not in receipt:
            if receipt.get("sampler_save_started"):
                raise RuntimeError(
                    f"reconcile the pending sampler save in {receipt_path}"
                )
            training_client = service_client.create_training_client_from_state(
                external_path, base_model=spec.base_model
            ).result()
            receipt.update(
                sampler_save_started=True,
                training_run_id=str(training_client.model_id),
                sampler_name="adapter-import-baseline",
                sdk_version=version("tinker"),
            )
            _save(receipt_path, receipt)
            checkpoint = training_client.save_weights_for_sampler(
                receipt["sampler_name"]
            ).result()
            _require_checkpoint(checkpoint.path, "sampler_weights")
            receipt["sampler_path"] = checkpoint.path
            _save(receipt_path, receipt)
        sampler = service_client.create_sampling_client(
            model_path=receipt["sampler_path"]
        ).result()
        output = sampler.sample(
            prompt=tinker.ModelInput.from_ints(list(prompt_token_ids)),
            num_samples=1,
            sampling_params=tinker.SamplingParams(**sampling),
        ).result()
        if len(output.sequences) != 1:
            raise ValueError("Tinker smoke did not return one sequence")
        sequence = output.sequences[0]
        receipt.update(
            output_tokens=list(sequence.tokens),
            stop_reason=sequence.stop_reason,
            sequence_id=sequence.sequence_id,
            usage={
                "input_tokens": len(prompt_token_ids),
                "output_tokens": len(sequence.tokens),
                "prompt_cache_hit_tokens": output.prompt_cache_hit_tokens,
            },
        )
        _save(receipt_path, receipt)
        if not sequence.tokens:
            raise ValueError("Tinker smoke returned an empty sequence")
        return read_artifact(receipt_path)
