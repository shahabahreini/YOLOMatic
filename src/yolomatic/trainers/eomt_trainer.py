"""Fine-tuning and inference for EoMT (DINOv3 ViT-L) on instance and semantic masks."""
from __future__ import annotations

import contextlib
import io
import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image
from rich.panel import Panel
from rich.table import Table

from yolomatic.benchmark.metrics import polygon_to_mask
from yolomatic.cli.result import CommandResult
from yolomatic.trainers.common import (
    effective_clearml_settings,
    maybe_upload_clearml_checkpoint,
    timestamp_for_run,
    unique_run_dir,
)
from yolomatic.ui.theme import CONSOLE
from yolomatic.utils.logging_setup import log_exception
from yolomatic.utils.ml_dependencies import MLDependencyError, import_cv2, import_eomt_transformers
from yolomatic.utils.project import EOMT_METADATA_FILE, read_eomt_metadata
from yolomatic.utils.semantic import (
    BACKGROUND_CLASS_NAME,
    IGNORE_INDEX,
    semantic_background_index,
    semantic_class_names,
    semantic_pixel_value,
)
from yolomatic.utils.training_preflight import resolve_training_device

console = CONSOLE
logger = logging.getLogger(__name__)

STRATEGIES = ("last_blocks", "full")
PATCH_SIZE = 16
MAX_DETECTIONS = 100
# All published EoMT checkpoints use ImageNet normalisation.
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# Geometry: one resize/crop/flip/pad shared by the image and its masks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Geometry:
    height: int  # size after resizing, before cropping or padding
    width: int
    top: int = 0
    left: int = 0
    flip: bool = False


def fit_geometry(height: int, width: int, canvas: int, scale: float = 1.0) -> Geometry:
    """Resize so the longest side equals ``canvas * scale``."""
    ratio = canvas * scale / max(height, width)
    return Geometry(max(1, round(height * ratio)), max(1, round(width * ratio)))


def random_geometry(height: int, width: int, canvas: int, scale: tuple[float, float], flip_prob: float) -> Geometry:
    fitted = fit_geometry(height, width, canvas, random.uniform(*scale))
    return Geometry(
        fitted.height,
        fitted.width,
        random.randint(0, max(0, fitted.height - canvas)),
        random.randint(0, max(0, fitted.width - canvas)),
        random.random() < flip_prob,
    )


def _crop_and_pad(array: torch.Tensor, geometry: Geometry, canvas: int, fill: int) -> torch.Tensor:
    """Crop/flip a ``(..., H, W)`` tensor and pad it bottom-right to the canvas."""
    array = array[..., geometry.top : geometry.top + canvas, geometry.left : geometry.left + canvas]
    if geometry.flip:
        array = array.flip(-1)
    pad = (0, canvas - array.shape[-1], 0, canvas - array.shape[-2])
    return torch.nn.functional.pad(array, pad, value=fill)


def prepare_image(image: Image.Image, geometry: Geometry, canvas: int) -> torch.Tensor:
    """Match the EoMT image processor: bilinear resize, zero padding, then normalise."""
    from torchvision.transforms.v2 import functional as tvf

    tensor = tvf.pil_to_tensor(image.convert("RGB"))
    tensor = tvf.resize(tensor, [geometry.height, geometry.width], antialias=True)
    tensor = _crop_and_pad(tensor, geometry, canvas, 0)
    return tvf.normalize(tensor.float() / 255, list(IMAGE_MEAN), list(IMAGE_STD))


def prepare_mask(mask: np.ndarray, geometry: Geometry, canvas: int, fill: int) -> torch.Tensor:
    resized = import_cv2().resize(mask, (geometry.width, geometry.height), interpolation=0)  # 0: nearest
    return _crop_and_pad(torch.from_numpy(resized.copy()), geometry, canvas, fill)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    path: Path
    size: tuple[int, int]  # (height, width)
    annotations: list[dict[str, Any]] = field(default_factory=list)
    mask_path: Path | None = None


def decode_segmentation(segmentation: Any, height: int, width: int) -> np.ndarray | None:
    """COCO polygons or RLE to a boolean mask; ``None`` when there is no mask."""
    if isinstance(segmentation, dict):
        from pycocotools import mask as mask_utils

        rle: Any = segmentation
        if isinstance(rle.get("counts"), list):
            rle = mask_utils.frPyObjects(rle, *rle["size"])
        return mask_utils.decode(rle).astype(bool)
    polygons = [part for part in segmentation or [] if isinstance(part, list) and len(part) >= 6]
    if not polygons:
        return None
    mask = np.zeros((height, width), dtype=bool)
    for polygon in polygons:
        mask |= polygon_to_mask(polygon, width, height)
    return mask


def load_coco_samples(annotations_path: Path, image_root: Path) -> list[Sample]:
    """Read a COCO file. ``class_id`` is the index of the category sorted by id."""
    coco = json.loads(annotations_path.read_text(encoding="utf-8"))
    index = {cat_id: i for i, cat_id in enumerate(sorted({int(c["id"]) for c in coco.get("categories", [])}))}
    samples = {
        image["id"]: Sample(image_root / image["file_name"], (int(image["height"]), int(image["width"])))
        for image in coco.get("images", [])
    }
    for annotation in coco.get("annotations", []):
        sample = samples.get(annotation["image_id"])
        if sample is not None and int(annotation["category_id"]) in index:
            sample.annotations.append({**annotation, "class_id": index[int(annotation["category_id"])]})
    return list(samples.values())


def load_dense_samples(image_dirs: list[Path], masks_dir: str) -> list[Sample]:
    """Pair images with ``masks_dir`` PNGs, swapping the last ``images`` folder as Ultralytics does."""
    from yolomatic.datasets.core import _iter_images

    samples = []
    for image_dir in image_dirs:
        parts = list(image_dir.parts)
        if "images" in parts:
            parts[len(parts) - 1 - parts[::-1].index("images")] = masks_dir
            mask_root = Path(*parts)
        else:
            mask_root = image_dir.parent / masks_dir
        for path in _iter_images(image_dir):
            mask_path = (mask_root / path.relative_to(image_dir)).with_suffix(".png")
            if mask_path.exists():
                with Image.open(path) as image:
                    samples.append(Sample(path, (image.height, image.width), mask_path=mask_path))
    return samples


def load_split(dataset: dict[str, Any], split: str) -> list[Sample]:
    """Samples of one split from the ``dataset`` section of an EoMT config."""
    from yolomatic.datasets.core import (
        dense_masks_dir,
        discover_split_dirs,
        read_yaml_file,
        summarize_dataset,
    )

    root = Path(dataset.get("prepared_dir") or dataset["base_dir"])
    if dataset.get("prepared_format") == "semantic_masks":
        yaml_path = root / "data.yaml" if (root / "data.yaml").exists() else root / "dataset.yaml"
        image_dirs = discover_split_dirs(root, read_yaml_file(yaml_path) or {}).get(split, [])
        return load_dense_samples(image_dirs, dense_masks_dir(root) or "masks")
    info = summarize_dataset(root).splits.get(split)
    if info is None or not info.annotations_path:
        return []
    return load_coco_samples(Path(info.annotations_path), Path(info.image_root or root))


def label_names(classes: list[str], task: str, dense: bool) -> list[str]:
    """Names of the model's outputs, in index order (see ``yolomatic.utils.semantic``)."""
    names = [str(name) for name in classes]
    if task != "semantic":
        return names
    if len(names) <= 1:
        return [BACKGROUND_CLASS_NAME, *names]
    return names if dense else semantic_class_names(names)


def semantic_target(sample: Sample, num_classes: int) -> np.ndarray:
    """Dense class-index mask at the original image size."""
    if sample.mask_path is not None:
        with Image.open(sample.mask_path) as image:
            if image.mode not in ("L", "P"):
                raise ValueError(f"Semantic mask must be single-channel 8-bit: {sample.mask_path} is {image.mode}")
            return np.array(image, dtype=np.uint8)
    height, width = sample.size
    target = np.full((height, width), semantic_background_index(num_classes), dtype=np.uint8)
    for annotation in sample.annotations:
        mask = decode_segmentation(annotation.get("segmentation"), height, width)
        if mask is not None:
            target[mask] = semantic_pixel_value(annotation["class_id"], num_classes)
    return target


class EoMTDataset(torch.utils.data.Dataset):
    """Yields image tensors with one binary mask and class id per object (or per class)."""

    def __init__(
        self,
        samples: list[Sample],
        task: str,
        num_classes: int,
        canvas: int,
        augment: dict[str, float] | None = None,
    ) -> None:
        self.samples = samples
        self.task = task
        self.num_classes = num_classes
        self.canvas = canvas
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        with Image.open(sample.path) as image:
            image = image.convert("RGB")
        if self.augment:
            geometry = random_geometry(
                image.height, image.width, self.canvas,
                (self.augment["scale_min"], self.augment["scale_max"]), self.augment["flip_prob"],
            )
        else:
            geometry = fit_geometry(image.height, image.width, self.canvas)
        masks, labels = self._semantic(sample, geometry) if self.task == "semantic" else self._instances(sample, geometry)
        return {
            "pixel_values": prepare_image(image, geometry, self.canvas),
            "mask_labels": masks,
            "class_labels": labels,
            "index": index,
        }

    def _semantic(self, sample: Sample, geometry: Geometry) -> tuple[torch.Tensor, torch.Tensor]:
        target = prepare_mask(semantic_target(sample, self.num_classes), geometry, self.canvas, IGNORE_INDEX)
        labels = torch.unique(target)
        labels = labels[labels != IGNORE_INDEX].long()
        return (target[None] == labels[:, None, None]).float(), labels

    def _instances(self, sample: Sample, geometry: Geometry) -> tuple[torch.Tensor, torch.Tensor]:
        masks, labels = [], []
        for annotation in sample.annotations:
            if annotation.get("iscrowd"):
                continue
            decoded = decode_segmentation(annotation.get("segmentation"), *sample.size)
            if decoded is None:
                continue
            mask = prepare_mask(decoded.astype(np.uint8), geometry, self.canvas, 0)
            if mask.any():  # random crops can remove an object entirely
                masks.append(mask)
                labels.append(annotation["class_id"])
        if not masks:
            return torch.zeros((0, self.canvas, self.canvas)), torch.zeros(0, dtype=torch.long)
        return torch.stack(masks).float(), torch.tensor(labels, dtype=torch.long)


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Images stack; masks stay a list because object counts differ."""
    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "mask_labels": [item["mask_labels"] for item in batch],
        "class_labels": [item["class_labels"] for item in batch],
        "index": [item["index"] for item in batch],
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_model(source: str, names: list[str], input_size: int) -> Any:
    """Load EoMT weights and fit the class head to ``names``."""
    transformers = import_eomt_transformers()
    config = transformers.AutoConfig.from_pretrained(source)
    if config.model_type != "eomt_dinov3":
        raise ValueError(f"{source} is a '{config.model_type}' checkpoint, not EoMT-DINOv3.")
    same_classes = [config.id2label[i] for i in sorted(config.id2label)] == names
    config.id2label = dict(enumerate(names))
    config.label2id = {name: i for i, name in enumerate(names)}
    # The model fixes its patch grid at construction, so the size must be set first.
    config.image_size = input_size
    model = transformers.EomtDinov3ForUniversalSegmentation.from_pretrained(
        source, config=config, ignore_mismatched_sizes=True, dtype=torch.float32
    )
    if not same_classes:
        # An equal class count would otherwise keep a head trained for other classes.
        torch.nn.init.normal_(model.class_predictor.weight, std=config.initializer_range)
        torch.nn.init.zeros_(model.class_predictor.bias)
    # Published checkpoints store zeros here, which makes the class loss 0/0 = NaN.
    model.criterion.empty_weight.fill_(1.0)
    model.criterion.empty_weight[-1] = config.no_object_weight
    return model


def is_early_parameter(name: str, model: Any) -> bool:
    """True for the embeddings and every block before the ones that see the queries."""
    if name.startswith("embeddings."):
        return True
    first_query_block = model.config.num_hidden_layers - model.config.num_blocks
    return name.startswith("layers.") and int(name.split(".")[1]) < first_query_block


def apply_strategy(model: Any, strategy: str) -> int:
    """Freeze what ``strategy`` does not train; returns the trainable parameter count."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown EoMT strategy '{strategy}'. Choose one of: {', '.join(STRATEGIES)}.")
    for name, parameter in model.named_parameters():
        parameter.requires_grad = strategy == "full" or not is_early_parameter(name, model)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def optimizer_groups(model: Any, learning_rate: float, backbone_lr_mult: float) -> list[dict[str, Any]]:
    early, late = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (early if is_early_parameter(name, model) else late).append(parameter)
    groups = [{"params": late, "lr": learning_rate}]
    if early:
        groups.append({"params": early, "lr": learning_rate * backbone_lr_mult})
    return groups


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------

def _resize_logits(logits: torch.Tensor, canvas: int, geometry: Geometry, size: tuple[int, int]) -> torch.Tensor:
    """``(N, h, w)`` mask logits to the original image size, dropping the padding."""
    interpolate = torch.nn.functional.interpolate
    logits = interpolate(logits[None].float(), size=(canvas, canvas), mode="bilinear")
    logits = logits[..., : geometry.height, : geometry.width]
    return interpolate(logits, size=size, mode="bilinear")[0]


def instance_predictions(
    mask_logits: torch.Tensor,
    class_logits: torch.Tensor,
    size: tuple[int, int],
    canvas: int,
    *,
    threshold: float = 0.0,
    one_class_per_query: bool = False,
) -> list[dict[str, Any]]:
    """Best ``MAX_DETECTIONS`` masks as RLE, sorted by score.

    Every query keeps its own mask: the stock post-processing paints them onto one
    map, so overlapping objects lose pixels and mAP drops. Masks are resized a few
    at a time because 200 full-size float masks do not fit in memory.
    """
    from pycocotools import mask as mask_utils

    probabilities = class_logits.float().softmax(-1)[:, :-1]
    if one_class_per_query:
        probabilities = probabilities * (probabilities == probabilities.max(-1, keepdim=True).values)
    scores, flat = probabilities.flatten().topk(min(MAX_DETECTIONS, probabilities.numel()))
    keep = scores > threshold  # mask quality is at most 1, so this never drops a valid result
    scores, flat = scores[keep], flat[keep]
    queries, classes = flat // probabilities.shape[1], flat % probabilities.shape[1]
    geometry = fit_geometry(*size, canvas)
    results: list[dict[str, Any]] = []
    for start in range(0, len(scores), 10):
        chunk = slice(start, start + 10)
        logits = _resize_logits(mask_logits[queries[chunk]], canvas, geometry, size)
        masks = logits > 0
        area = masks.flatten(1).sum(1)
        quality = (logits.sigmoid() * masks).flatten(1).sum(1) / area.clamp_min(1)
        final = (scores[chunk] * quality).tolist()
        for mask, score, label, pixels in zip(masks.cpu().numpy(), final, classes[chunk].tolist(), area.tolist()):
            if pixels and score >= threshold:
                rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
                results.append({"class_id": label, "score": score, "segmentation": rle})
    return sorted(results, key=lambda item: item["score"], reverse=True)


def semantic_prediction(
    mask_logits: torch.Tensor, class_logits: torch.Tensor, size: tuple[int, int], canvas: int
) -> np.ndarray:
    """Class-index map at the original size.

    Classes are chosen at the network's resolution and then enlarged, so memory
    does not grow with ``classes x image pixels``.
    """
    geometry = fit_geometry(*size, canvas)
    masks = _resize_logits(mask_logits, canvas, geometry, (geometry.height, geometry.width)).sigmoid()
    scores = torch.einsum("qc,qhw->chw", class_logits.float().softmax(-1)[:, :-1], masks)
    labels = scores.argmax(0).to(torch.uint8).cpu().numpy()
    return import_cv2().resize(labels, (size[1], size[0]), interpolation=0)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class InstanceEvaluator:
    """COCO mask mAP over a list of samples."""

    metric = "eval_map"

    def __init__(self, samples: list[Sample], names: list[str]) -> None:
        self.samples = samples
        self.names = names
        self.predictions: list[dict[str, Any]] = []

    def add(self, index: int, mask_logits: torch.Tensor, class_logits: torch.Tensor, canvas: int) -> None:
        for item in instance_predictions(mask_logits, class_logits, self.samples[index].size, canvas):
            self.predictions.append({
                "image_id": index, "category_id": item["class_id"],
                "segmentation": item["segmentation"], "score": item["score"],
            })

    def compute(self) -> dict[str, float]:
        from pycocotools import mask as mask_utils
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval

        annotations = []
        for index, sample in enumerate(self.samples):
            for annotation in sample.annotations:
                mask = decode_segmentation(annotation.get("segmentation"), *sample.size)
                if mask is None or not mask.any():
                    continue
                rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
                annotations.append({
                    "id": len(annotations) + 1, "image_id": index, "category_id": annotation["class_id"],
                    "segmentation": rle, "area": float(mask.sum()), "iscrowd": int(annotation.get("iscrowd", 0)),
                    "bbox": mask_utils.toBbox(rle).tolist(),
                })
        if not annotations or not self.predictions:
            return {"eval_map": 0.0, "eval_map50": 0.0, "eval_map75": 0.0}
        with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints its own report
            truth: Any = COCO()
            truth.dataset = {
                "info": {},
                "images": [{"id": i, "height": s.size[0], "width": s.size[1]} for i, s in enumerate(self.samples)],
                "categories": [{"id": i, "name": name} for i, name in enumerate(self.names)],
                "annotations": annotations,
            }
            truth.createIndex()
            evaluation = COCOeval(truth, truth.loadRes(self.predictions), "segm")
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        # COCOeval reports -1 when a figure is undefined.
        values = [max(0.0, float(value)) for value in evaluation.stats[:3]]
        return dict(zip(("eval_map", "eval_map50", "eval_map75"), values))


class SemanticEvaluator:
    """mIoU from a running confusion matrix, so no full-size masks are kept."""

    metric = "eval_miou"

    def __init__(self, samples: list[Sample], names: list[str], num_classes: int) -> None:
        self.samples = samples
        self.num_classes = num_classes
        self.size = len(names)
        self.confusion = np.zeros((self.size, self.size), dtype=np.int64)

    def add(self, index: int, mask_logits: torch.Tensor, class_logits: torch.Tensor, canvas: int) -> None:
        truth = semantic_target(self.samples[index], self.num_classes)
        self.update(semantic_prediction(mask_logits, class_logits, truth.shape, canvas), truth)

    def update(self, prediction: np.ndarray, truth: np.ndarray) -> None:
        valid = truth != IGNORE_INDEX
        pairs = self.size * truth[valid].astype(np.int64) + prediction[valid]
        self.confusion += np.bincount(pairs, minlength=self.size**2).reshape(self.size, self.size)

    def compute(self) -> dict[str, float]:
        correct = np.diag(self.confusion).astype(float)
        union = self.confusion.sum(0) + self.confusion.sum(1) - correct
        present = union > 0  # a class in neither truth nor prediction has no IoU
        return {
            "eval_miou": float((correct[present] / union[present]).mean()) if present.any() else 0.0,
            "eval_pixel_accuracy": float(correct.sum() / max(1, self.confusion.sum())),
        }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _make_trainer_class(evaluator_factory: Any, canvas: int, training: dict[str, Any]) -> Any:
    from transformers import Trainer

    class EoMTTrainer(Trainer):
        _evaluator: Any = None

        def create_optimizer(self, model: Any = None) -> torch.optim.Optimizer:
            if self.optimizer is None:
                learning_rate = float(training["learning_rate"])
                self.optimizer = torch.optim.AdamW(
                    optimizer_groups(self.model, learning_rate, float(training["backbone_lr_mult"])),
                    lr=learning_rate, weight_decay=float(training["weight_decay"]),
                )
            return self.optimizer

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            outputs = model(**{key: value for key, value in inputs.items() if key != "index"})
            return (outputs.loss, outputs) if return_outputs else outputs.loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            inputs = self._prepare_inputs(inputs)
            with torch.no_grad(), self.compute_loss_context_manager():
                loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
            for position, index in enumerate(inputs["index"]):
                self._evaluator.add(
                    int(index), outputs.masks_queries_logits[position], outputs.class_queries_logits[position], canvas
                )
            return loss.detach(), None, None

        def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
            self._evaluator = evaluator_factory()
            metrics = super().evaluate(*args, **kwargs)
            scores = self._evaluator.compute()
            self.log(scores)
            metrics.update(scores)
            return metrics

    return EoMTTrainer


def validate_training(training: dict[str, Any]) -> None:
    size = int(training["input_size"])
    if size < 64 or size % PATCH_SIZE:
        raise ValueError(f"training.input_size must be a multiple of {PATCH_SIZE} and at least 64, got {size}.")
    if not 0 < float(training["scale_min"]) <= float(training["scale_max"]):
        raise ValueError("training.scale_min must be above 0 and no larger than training.scale_max.")


def write_metadata(run_dir: Path, config: dict[str, Any], names: list[str]) -> None:
    """Save what ``config.json`` cannot say, above all instance versus semantic."""
    payload = {
        "task": config["settings"]["task"],
        "model_type": config["settings"]["model_type"],
        "classes": names,
        "input_size": int(config["training"]["input_size"]),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / EOMT_METADATA_FILE).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _training_arguments(training: dict[str, Any], run_dir: Path, steps: int, metric: str | None) -> Any:
    from transformers import TrainingArguments

    cuda = str(training["device"]).startswith("cuda") and torch.cuda.is_available()
    amp = bool(training.get("amp", True)) and cuda
    bf16 = amp and torch.cuda.is_bf16_supported()
    arguments = TrainingArguments(
        output_dir=str(run_dir),
        num_train_epochs=float(training["epochs"]),
        per_device_train_batch_size=int(training["batch_size"]),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(training["grad_accum_steps"]),
        learning_rate=float(training["learning_rate"]),
        warmup_steps=int(steps * float(training["warmup_ratio"])),
        lr_scheduler_type="polynomial",
        lr_scheduler_kwargs={"power": 0.9, "lr_end": 0.0},
        max_grad_norm=float(training["max_grad_norm"]),
        bf16=bf16,
        fp16=amp and not bf16,
        use_cpu=str(training["device"]) == "cpu",
        eval_strategy="epoch" if metric else "no",
        save_strategy="epoch",
        save_total_limit=1,  # Trainer still keeps the best checkpoint besides the newest
        load_best_model_at_end=metric is not None,
        metric_for_best_model=metric,
        greater_is_better=True if metric else None,
        logging_steps=max(1, min(10, steps // int(training["epochs"]))),  # small datasets log every epoch
        logging_nan_inf_filter=False,  # show a broken loss instead of hiding it
        report_to=["tensorboard"],
        dataloader_num_workers=int(training["workers"]),
        remove_unused_columns=False,
        seed=int(training["seed"]),
    )
    # Trainer would wrap the model in DataParallel, which cannot split lists of masks.
    if arguments.n_gpu > 1:
        arguments._n_gpu = 1
        console.print("[yellow]Several GPUs found; EoMT trains on the first one.[/yellow]")
    return arguments


def _device(requested: Any) -> str:
    resolution = resolve_training_device(requested)
    if resolution.cancelled:
        raise KeyboardInterrupt
    device = str(resolution.device or "cpu").lower()
    if device in {"0", "cuda", "cuda:0"}:
        return "cuda"
    if device in {"cpu", "mps"}:
        return device
    raise ValueError(
        f"EoMT trains on one device: use cuda, mps or cpu, not '{device}'. "
        "To pick another GPU, set CUDA_VISIBLE_DEVICES and keep device: cuda."
    )


def _clearml_task(config: dict[str, Any], run_name: str) -> Any:
    settings = effective_clearml_settings(config)
    if not settings.get("enabled", True):
        return None
    try:
        from clearml import Task

        task = Task.init(project_name=settings.get("project_name", "EoMT Training"), task_name=run_name, tags=["EoMT"])
    except Exception as error:
        if settings.get("require_configured", False):
            raise RuntimeError(f"ClearML is required but not configured: {error}") from error
        console.print(f"[bold yellow]ClearML is not configured: {error}[/bold yellow]")
        return None
    if settings.get("log_hyperparameters", True):
        task.connect({key: config.get(key, {}) for key in ("settings", "dataset", "training")})
    return task


def _save_processor(folder: Path, input_size: int) -> None:
    """Let plain ``transformers`` code load the folder too."""
    from transformers import EomtImageProcessor

    EomtImageProcessor(
        size={"shortest_edge": input_size, "longest_edge": input_size}, do_pad=True, do_split_image=False,
        image_mean=list(IMAGE_MEAN), image_std=list(IMAGE_STD),
    ).save_pretrained(folder)


def print_config_summary(config: dict[str, Any], train_count: int, val_count: int) -> None:
    training = config["training"]
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Category", style="dim", width=22)
    table.add_column("Details")
    for label, value in {
        "Model": config["settings"]["model_type"],
        "Task": config["settings"]["task"],
        "Starting weights": config["model"]["base_model"],
        "Images": f"{train_count} train, {val_count} validation",
        "Input size": training["input_size"],
        "Strategy": training["strategy"],
        "Effective batch": int(training["batch_size"]) * int(training["grad_accum_steps"]),
        "Device": training["device"],
    }.items():
        table.add_row(label, str(value))
    console.print(Panel.fit("[bold]EoMT Configuration Summary[/bold]", style="bold blue"))
    console.print(table)


def train_from_config(config_file: str | Path) -> Path:
    config = yaml.safe_load(Path(config_file).read_text(encoding="utf-8"))
    import_eomt_transformers()
    training, dataset, task = config["training"], config["dataset"], config["settings"]["task"]
    validate_training(training)
    training["device"] = _device(training.get("device"))
    random.seed(int(training["seed"]))

    classes = [str(name) for name in dataset.get("classes") or []]
    dense = dataset.get("prepared_format") == "semantic_masks"
    names = label_names(classes, task, dense)
    if not classes or len(names) >= IGNORE_INDEX:
        raise ValueError(f"EoMT needs between 1 and {IGNORE_INDEX - 2} classes; the dataset has {len(classes)}.")
    # Dense multi-class masks already count background as a class.
    num_classes = len(classes) - 1 if dense and len(classes) > 1 else len(classes)
    train_samples, val_samples = load_split(dataset, "train"), load_split(dataset, "val")
    has_masks = any(s.mask_path or any(a.get("segmentation") for a in s.annotations) for s in train_samples)
    if not has_masks:
        raise ValueError(
            f"No training masks found in {dataset.get('prepared_dir')}. EoMT needs polygon, COCO mask or "
            "dense mask labels; bounding boxes alone are not enough."
        )

    canvas = int(training["input_size"])
    print_config_summary(config, len(train_samples), len(val_samples))
    model = load_model(str(config["model"]["base_model"]), names, canvas)
    trainable = apply_strategy(model, str(training["strategy"]))
    console.print(f"[dim]Training {trainable / 1e6:.1f}M parameters.[/dim]")

    run_dir = unique_run_dir(Path(training.get("output_dir") or "runs/eomt"), timestamp_for_run())
    write_metadata(run_dir, config, names)

    def evaluator() -> InstanceEvaluator | SemanticEvaluator:
        if task == "semantic":
            return SemanticEvaluator(val_samples, names, num_classes)
        return InstanceEvaluator(val_samples, names)

    metric = evaluator().metric if val_samples else None
    if metric is None:
        console.print("[yellow]No validation split: the last epoch is saved, with no score.[/yellow]")
    augment = {key: float(training[key]) for key in ("scale_min", "scale_max", "flip_prob")}
    batches = -(-len(train_samples) // int(training["batch_size"]))
    steps = -(-batches // int(training["grad_accum_steps"])) * int(training["epochs"])
    clearml_task = _clearml_task(config, run_dir.name)
    try:
        trainer = _make_trainer_class(evaluator, canvas, training)(
            model=model,
            args=_training_arguments(training, run_dir, steps, metric),
            train_dataset=EoMTDataset(train_samples, task, num_classes, canvas, augment),
            eval_dataset=EoMTDataset(val_samples, task, num_classes, canvas) if val_samples else None,
            data_collator=collate,
        )
        console.print("\n[bold green]Starting EoMT training...[/bold green]")
        trainer.train()
        best = run_dir / "best"
        trainer.save_model(str(best))
        write_metadata(best, config, names)
        _save_processor(best, canvas)
        if metric and trainer.state.best_metric is not None:
            console.print(f"[bold green]Best {metric.removeprefix('eval_')}: {trainer.state.best_metric:.4f}[/bold green]")
        maybe_upload_clearml_checkpoint(clearml_task, best, config, console)
        if config.get("roboflow", {}).get("upload", False):
            console.print("[yellow]Skipping Roboflow upload: it does not accept EoMT models.[/yellow]")
        return best
    finally:
        if clearml_task is not None:
            clearml_task.close()


def main(config_file: str | Path) -> CommandResult:
    try:
        best = train_from_config(config_file)
    except KeyboardInterrupt:
        return CommandResult.cancelled("EoMT training interrupted.")
    except MLDependencyError as error:
        return CommandResult.failed(str(error))
    except Exception as error:  # noqa: BLE001
        log_path = log_exception(error, "EoMT training")
        hint = f"Full traceback in {log_path}" if log_path else None
        if "out of memory" in str(error).lower():
            hint = "Lower batch_size or input_size, or use strategy: last_blocks."
        return CommandResult.failed(f"EoMT training failed: {error}", hint=hint)
    return CommandResult.ok("EoMT training completed.", outputs={"Model": best}, review=True)


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

class EoMTPredictor:
    """A trained EoMT folder, loaded once and applied to many images."""

    def __init__(self, weight_dir: Path) -> None:
        metadata = read_eomt_metadata(weight_dir)
        if metadata is None:
            raise ValueError(f"{weight_dir} has no {EOMT_METADATA_FILE}; it was not trained by YOLOmatic.")
        transformers = import_eomt_transformers()
        self.task = str(metadata["task"])
        self.names = [str(name) for name in metadata["classes"]]
        self.canvas = int(metadata["input_size"])
        self.device = (
            "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.model = transformers.EomtDinov3ForUniversalSegmentation.from_pretrained(str(weight_dir))
        self.model.to(self.device).eval()

    def _logits(self, image: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        pixels = prepare_image(image, fit_geometry(image.height, image.width, self.canvas), self.canvas)
        with torch.inference_mode():
            outputs = self.model(pixel_values=pixels[None].to(self.device))
        return outputs.masks_queries_logits[0], outputs.class_queries_logits[0]

    def save_prediction(self, image_path: Path, output_dir: Path, conf: float) -> None:
        """Write ``<name>.jpg`` (overlay) plus ``<name>.json`` or ``<name>_classes.png``."""
        cv2 = import_cv2()
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        size = (image.height, image.width)
        canvas = np.array(image)
        palette = np.random.default_rng(0).integers(60, 256, size=(len(self.names), 3))
        mask_logits, class_logits = self._logits(image)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = image_path.stem
        if self.task == "semantic":
            labels = semantic_prediction(mask_logits, class_logits, size, self.canvas)
            cv2.imwrite(str(output_dir / f"{stem}_classes.png"), labels)
            colours = palette.copy()
            if BACKGROUND_CLASS_NAME in self.names:
                colours[self.names.index(BACKGROUND_CLASS_NAME)] = 0
            canvas = (canvas * 0.5 + colours[labels] * 0.5).astype(np.uint8)
        else:
            canvas = self._draw_instances(image_path, canvas, mask_logits, class_logits, conf, palette, output_dir)
        cv2.imwrite(str(output_dir / f"{stem}.jpg"), canvas[:, :, ::-1])

    def _draw_instances(
        self, image_path: Path, canvas: np.ndarray, mask_logits: torch.Tensor, class_logits: torch.Tensor,
        conf: float, palette: np.ndarray, output_dir: Path,
    ) -> np.ndarray:
        from pycocotools import mask as mask_utils

        cv2 = import_cv2()
        records = []
        size = (canvas.shape[0], canvas.shape[1])
        found = instance_predictions(
            mask_logits, class_logits, size, self.canvas, threshold=conf, one_class_per_query=True
        )
        for item in found:
            mask = mask_utils.decode(item["segmentation"])
            colour = palette[item["class_id"]]
            canvas[mask > 0] = (canvas[mask > 0] * 0.5 + colour * 0.5).astype(np.uint8)
            x, y, width, height = mask_utils.toBbox(item["segmentation"]).tolist()
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            name = self.names[item["class_id"]]
            records.append({
                "class_id": item["class_id"],
                "class_name": name,
                "score": round(item["score"], 4),
                "box_xyxy": [x, y, x + width, y + height],
                "segmentation": [c.reshape(-1).tolist() for c in contours if len(c) >= 3],
            })
            rgb = tuple(int(value) for value in colour)
            cv2.rectangle(canvas, (int(x), int(y)), (int(x + width), int(y + height)), rgb, 2)
            cv2.putText(
                canvas, f"{name} {item['score']:.2f}", (int(x), max(12, int(y) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, rgb, 1, cv2.LINE_AA,
            )
        payload = {"image": str(image_path), "predictions": records}
        (output_dir / f"{image_path.stem}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return canvas
