from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RFDETRVariant:
    model: str
    class_name: str
    task: str
    size: str
    resolution: int
    map_5095: float | None
    latency_ms: float | None
    params_m: float | None
    license: str
    plus: bool = False


# Accuracy (COCO val2017; mask mAP for "-Seg-") and T4 latency from the RF-DETR README, 2026-12-29.
RFDETR_VARIANTS: dict[str, RFDETRVariant] = {
    "RF-DETR-Atto": RFDETRVariant(
        "RF-DETR-Atto", "RFDETRAtto", "detection", "A", 380, 30.5, 1.0, 7.4, "PML-1.0", True
    ),
    "RF-DETR-Femto": RFDETRVariant(
        "RF-DETR-Femto", "RFDETRFemto", "detection", "F", 384, 37.8, 1.4, 7.9, "PML-1.0", True
    ),
    "RF-DETR-Pico": RFDETRVariant(
        "RF-DETR-Pico", "RFDETRPico", "detection", "P", 560, 41.6, 1.7, 8.4, "PML-1.0", True
    ),
    "RF-DETR-Nano": RFDETRVariant(
        "RF-DETR-Nano", "RFDETRNano", "detection", "N", 384, 48.4, 2.3, 30.5, "Apache-2.0"
    ),
    "RF-DETR-Small": RFDETRVariant(
        "RF-DETR-Small", "RFDETRSmall", "detection", "S", 512, 53.0, 3.5, 32.1, "Apache-2.0"
    ),
    "RF-DETR-Medium": RFDETRVariant(
        "RF-DETR-Medium", "RFDETRMedium", "detection", "M", 576, 54.7, 4.4, 33.7, "Apache-2.0"
    ),
    "RF-DETR-Large": RFDETRVariant(
        "RF-DETR-Large", "RFDETRLarge", "detection", "L", 704, 56.5, 6.8, 33.9, "Apache-2.0"
    ),
    "RF-DETR-XLarge": RFDETRVariant(
        "RF-DETR-XLarge", "RFDETRXLarge", "detection", "XL", 700, 58.6, 11.5, 126.4, "PML-1.0", True
    ),
    "RF-DETR-2XLarge": RFDETRVariant(
        "RF-DETR-2XLarge", "RFDETR2XLarge", "detection", "2XL", 880, 60.1, 17.2, 126.9, "PML-1.0", True
    ),
    "RF-DETR-Seg-Nano": RFDETRVariant(
        "RF-DETR-Seg-Nano", "RFDETRSegNano", "segmentation", "N", 312, 40.3, 3.4, 33.6, "Apache-2.0"
    ),
    "RF-DETR-Seg-Small": RFDETRVariant(
        "RF-DETR-Seg-Small", "RFDETRSegSmall", "segmentation", "S", 384, 43.1, 4.4, 33.7, "Apache-2.0"
    ),
    "RF-DETR-Seg-Medium": RFDETRVariant(
        "RF-DETR-Seg-Medium", "RFDETRSegMedium", "segmentation", "M", 432, 45.3, 5.9, 35.7, "Apache-2.0"
    ),
    "RF-DETR-Seg-Large": RFDETRVariant(
        "RF-DETR-Seg-Large", "RFDETRSegLarge", "segmentation", "L", 504, 47.1, 8.8, 36.2, "Apache-2.0"
    ),
    "RF-DETR-Seg-XLarge": RFDETRVariant(
        "RF-DETR-Seg-XLarge", "RFDETRSegXLarge", "segmentation", "XL", 624, 48.8, 13.5, 38.1, "Apache-2.0"
    ),
    "RF-DETR-Seg-2XLarge": RFDETRVariant(
        "RF-DETR-Seg-2XLarge", "RFDETRSeg2XLarge", "segmentation", "2XL", 768, 49.9, 21.8, 38.6, "Apache-2.0"
    ),
    # Keypoint/pose is a preview architecture (RFDETRKeypointPreview), pretrained
    # on COCO person keypoints. Training accepts COCO keypoint JSON only.
    "RF-DETR-Keypoint": RFDETRVariant(
        "RF-DETR-Keypoint", "RFDETRKeypointPreview", "pose", "Preview", 640, None, None, None, "Apache-2.0"
    ),
}


RFDETR_FAMILY_KEYS = {"rfdetr", "rfdetr-seg", "rfdetr-pose"}


def is_rfdetr_model(value: str | None) -> bool:
    return bool(value) and str(value).lower().startswith("rf-detr")


def get_rfdetr_variant(model_choice: str) -> RFDETRVariant:
    try:
        return RFDETR_VARIANTS[model_choice]
    except KeyError as error:
        raise ValueError(f"Unknown RF-DETR model variant: {model_choice}") from error


def rfdetr_table_rows(task: str | None = None) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for variant in RFDETR_VARIANTS.values():
        if task is not None and variant.task != task:
            continue
        rows.append(
            {
                "Model": variant.model,
                "Input Size": variant.resolution,
                "mAPmask 50-95" if variant.task == "segmentation" else "mAPval 50-95": (
                    "-" if variant.map_5095 is None else variant.map_5095
                ),
                "Latency (ms)": "-" if variant.latency_ms is None else variant.latency_ms,
                "params (M)": "-" if variant.params_m is None else variant.params_m,
                "License": variant.license,
            }
        )
    return rows


_SIZE_TOKENS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("2xlarge", "2xl"), "2XLarge"),
    (("xlarge", "xl"), "XLarge"),
    (("large",), "Large"),
    (("medium",), "Medium"),
    (("small",), "Small"),
    (("nano",), "Nano"),
    (("pico",), "Pico"),
    (("femto",), "Femto"),
    (("atto",), "Atto"),
)


def _class_from_checkpoint_args(weight_path: Path) -> str | None:
    """Identify the variant from the args RF-DETR stores inside its checkpoint."""
    try:
        from yolomatic.utils.ml_dependencies import import_torch

        torch = import_torch()
        checkpoint = torch.load(str(weight_path), map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001 - missing torch, foreign or corrupt checkpoint
        return None
    if not isinstance(checkpoint, dict):
        return None
    known = {variant.class_name: variant for variant in RFDETR_VARIANTS.values()}
    if checkpoint.get("model_name") in known:
        return str(checkpoint["model_name"])
    args = checkpoint.get("args")
    if args is None:
        return None
    get = args.get if isinstance(args, dict) else (lambda key, default=None: getattr(args, key, default))
    resolution = get("resolution")
    if resolution is None:
        return None
    task = "segmentation" if get("segmentation_head", False) else "detection"
    # Atto, Femto and Pico are newer than ``model_name``, so a file without it is never one
    # of them. Femto also shares its resolution with Nano.
    matches = [
        name for name, v in known.items()
        if v.task == task and v.resolution == int(resolution) and v.size not in {"A", "F", "P"}
    ]
    return matches[0] if len(matches) == 1 else None


def infer_rfdetr_class(weight_path: Path | str, hint: str = "") -> str:
    """Return the RF-DETR model class name (e.g. ``RFDETRSegLarge``) for a checkpoint.

    Checkpoint metadata wins. The name-based fallback only looks at the run
    folder, the file name and ``hint``, split into whole tokens: matching
    substrings of the full path picked ``XLarge`` for ``/pixel_data/`` and the
    Seg class for any path under ``/segments/``.
    """
    path = Path(weight_path)
    from_checkpoint = _class_from_checkpoint_args(path) if path.is_file() else None
    if from_checkpoint:
        return from_checkpoint

    import re

    names = [path.stem, path.parent.name, path.parent.parent.name, hint]
    tokens = {token for name in names for token in re.split(r"[^a-z0-9]+", name.lower()) if token}
    prefix = "RFDETRSeg" if tokens & {"seg", "segment", "segmentation"} else "RFDETR"
    for aliases, size in _SIZE_TOKENS:
        if tokens.intersection(aliases):
            return f"{prefix}{size}"
    return f"{prefix}Medium"
