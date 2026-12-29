"""EoMT (Encoder-only Mask Transformer) variants with a DINOv3 ViT-L backbone.

Scores come from the authors' model zoo:
https://github.com/tue-mps/eomt/blob/master/model_zoo/dinov3.md
"""
from __future__ import annotations

from dataclasses import dataclass

EOMT_FAMILY = "eomt"
EOMT_LICENSE_NOTE = "MIT + DINOv3 License"


@dataclass(frozen=True)
class EoMTVariant:
    model: str
    hf_model_id: str
    task: str
    resolution: int
    metric: str
    score: float
    trained_on: str
    params_m: float = 315.0


EOMT_VARIANTS: dict[str, EoMTVariant] = {
    "EoMT-L-640-seg": EoMTVariant(
        "EoMT-L-640-seg", "tue-mps/eomt-dinov3-coco-instance-large-640",
        "segmentation", 640, "mAPmask 50-95", 45.9, "COCO",
    ),
    "EoMT-L-1280-seg": EoMTVariant(
        "EoMT-L-1280-seg", "tue-mps/eomt-dinov3-coco-instance-large-1280",
        "segmentation", 1280, "mAPmask 50-95", 49.9, "COCO",
    ),
    "EoMT-L-512-sem": EoMTVariant(
        "EoMT-L-512-sem", "tue-mps/eomt-dinov3-ade-semantic-large-512",
        "semantic", 512, "mIoU", 59.5, "ADE20K",
    ),
}


def is_eomt_model(value: str | None) -> bool:
    return bool(value) and str(value) in EOMT_VARIANTS


def get_eomt_variant(model_choice: str) -> EoMTVariant:
    try:
        return EOMT_VARIANTS[model_choice]
    except KeyError as error:
        raise ValueError(f"Unknown EoMT model variant: {model_choice}") from error


def eomt_table_rows(task: str) -> list[dict[str, object]]:
    return [
        {
            "Model": variant.model,
            "Input Size": variant.resolution,
            variant.metric: variant.score,
            "Trained on": variant.trained_on,
            "params (M)": variant.params_m,
            "License": EOMT_LICENSE_NOTE,
        }
        for variant in EOMT_VARIANTS.values()
        if variant.task == task
    ]
