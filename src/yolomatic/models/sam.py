from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SAMVariant:
    model: str
    hf_model_id: str
    task: str
    params_b: float
    description: str
    family: str = "sam3.1"


# Meta publishes SAM 3.1 only as a raw .pt file for its own code, so transformers
# cannot load it. Configs written by older YOLOmatic versions may still name it.
UNLOADABLE_SAM_MODEL = "facebook/sam3.1"

# "sam3.1" stays the internal family key: existing configs and run folders use it.
SAM_VARIANTS: dict[str, SAMVariant] = {
    "SAM 3": SAMVariant(
        model="SAM 3",
        hf_model_id="facebook/sam3",
        task="segmentation",
        params_b=0.848,
        description=(
            "SAM 3 — segment everything, by text concept, or from boxes."
        ),
        family="sam3.1",
    ),
}


def check_sam_model_id(model_id: str) -> None:
    """Fail early, with the fix, instead of on a missing file after the download starts."""
    if model_id.strip().lower() == UNLOADABLE_SAM_MODEL:
        raise ValueError(
            f"{UNLOADABLE_SAM_MODEL} has no weights that transformers can load. Use facebook/sam3 instead."
        )


def is_sam_model(value: str | None) -> bool:
    return bool(value) and str(value) in SAM_VARIANTS


def get_sam_variant(model_choice: str) -> SAMVariant:
    try:
        return SAM_VARIANTS[model_choice]
    except KeyError as error:
        raise ValueError(f"Unknown SAM model variant: {model_choice}") from error


def sam_table_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for variant in SAM_VARIANTS.values():
        rows.append(
            {
                "Model": variant.model,
                "Task": variant.task.title(),
                "Params (B)": variant.params_b,
                "HuggingFace ID": variant.hf_model_id,
                "Notes": "Gated — HF token required",
            }
        )
    return rows
