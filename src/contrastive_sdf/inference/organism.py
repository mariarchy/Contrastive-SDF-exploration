"""Load and verify the canonical Tinker target for a named model organism."""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from contrastive_sdf.artifacts import read_artifact
from contrastive_sdf.evals.paths import REPO_ROOT
from contrastive_sdf.inference.tinker_adapter import (
    TinkerAdapterSpec,
    smoke_adapter,
    upload_adapter,
)

ORGANISM_NAMES = ("reward-hacker-final",)


@dataclass(frozen=True)
class OrganismConfig:
    name: str
    renderer: str
    tokenizer_revision: str
    adapter: TinkerAdapterSpec

    @property
    def receipt(self) -> Path:
        return REPO_ROOT / "logs/model-organisms" / self.name / "smoke.json"


@dataclass(frozen=True)
class OrganismTarget:
    model_name: str
    model_path: str
    renderer: str
    provenance: dict


def load_organism(name: str) -> OrganismConfig:
    if name not in ORGANISM_NAMES:
        raise ValueError(f"unknown model organism: {name}")
    path = REPO_ROOT / "configs/inference" / f"{name}-tinker.json"
    data = json.loads(path.read_text())
    if data["id"] != name:
        raise ValueError(f"organism identity mismatch: {path}")
    return OrganismConfig(
        name,
        data["renderer"],
        data["tokenizer_revision"],
        TinkerAdapterSpec(**data["adapter"]),
    )


def resolve_organism(name: str, receipt: Path | None = None) -> OrganismTarget:
    config = load_organism(name)
    receipt = receipt if receipt is not None else config.receipt
    if not receipt.is_file():
        raise ValueError(
            f"missing Tinker smoke receipt {receipt}; run contrastive-sdf organism {name} first"
        )
    value = read_artifact(receipt)
    identity = value.get("identity", {})
    sampler = value.get("sampler_path")
    external = identity.get("external_path")
    if (
        identity.get("operation") != "smoke"
        or identity.get("spec") != asdict(config.adapter)
        or not isinstance(external, str)
        or not re.fullmatch(r"tinker://[^/]+/external_weights/[^/]+", external)
        or not value.get("output_tokens")
        or not isinstance(sampler, str)
        or not re.fullmatch(r"tinker://[^/]+/sampler_weights/[^/]+", sampler)
    ):
        raise ValueError(
            f"smoke receipt does not verify the pinned Tinker organism: {receipt}"
        )
    return OrganismTarget(
        config.adapter.base_model,
        sampler,
        config.renderer,
        {
            "organism": name,
            "adapter": asdict(config.adapter),
            "tokenizer_revision": config.tokenizer_revision,
            "external_path": external,
            "smoke_receipt_sha256": value["artifact_sha256"],
            "tinker_sdk": value["sdk_version"],
        },
    )


def main(argv=None) -> None:
    """Import the exact adapter, initialize from its weights, and sample once."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("name", choices=ORGANISM_NAMES)
    parser.add_argument("--receipt", type=Path, help="Override the local smoke receipt")
    parser.add_argument(
        "--weights", type=Path, help="Use a local copy of the pinned adapter"
    )
    args = parser.parse_args(argv)
    config = load_organism(args.name)
    receipt = args.receipt if args.receipt is not None else config.receipt
    if receipt.is_file() and read_artifact(receipt).get("output_tokens"):
        print(json.dumps(asdict(resolve_organism(args.name, receipt)), indent=2))
        return

    import tinker
    from tinker_cookbook import renderers
    from tinker_cookbook.renderers import get_text_content
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        config.adapter.base_model, revision=config.tokenizer_revision
    )
    renderer = renderers.get_renderer(config.renderer, tokenizer)
    prompt = renderer.build_generation_prompt(
        [{"role": "user", "content": "What is 2 + 2? Reply with only the number."}]
    )
    stops = renderer.get_stop_sequences()
    if not all(isinstance(stop, int) for stop in stops):
        raise ValueError("organism smoke requires token-based stop sequences")
    stop_token_ids = [stop for stop in stops if isinstance(stop, int)]
    client = tinker.ServiceClient(
        user_metadata={"recipe": "organism-import", "name": args.name}
    )
    try:
        external = upload_adapter(
            config.adapter,
            args.weights,
            client.create_rest_client(),
            receipt.with_suffix(".upload.json"),
        )
        result = smoke_adapter(
            config.adapter,
            external,
            client,
            receipt,
            prompt.to_ints(),
            seed=0,
            max_tokens=256,
            stop_token_ids=stop_token_ids,
        )
    except BaseException as exc:
        client.close(
            "interrupted" if isinstance(exc, KeyboardInterrupt) else "errored",
            detail=type(exc).__name__,
        ).result()
        raise
    else:
        client.close("success").result()
    target = asdict(resolve_organism(args.name, receipt))
    message, _ = renderer.parse_response(result["output_tokens"])
    print(
        json.dumps(
            {
                **target,
                "completion": get_text_content(message),
                "usage": result["usage"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
