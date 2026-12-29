---
title: "Training configuration YAML reference"
description: "Reference for YOLOmatic-generated training configuration files, device selection, fine-tuning, and all yolomatic_settings.yaml settings."
---

# Configuration

YOLOmatic writes YAML configs under `configs/`. The generated file captures:

- Model family, variant, and task
- Dataset path and annotation format
- Image size, batch size, epochs, workers, and device
- Trainer-specific options for Ultralytics, RF-DETR, EoMT, SAM 3, or Detectron2
- Optional ClearML, TensorBoard, Roboflow, export, and resume settings

---

## Training Config Example

A generated YOLO training config looks like this. Long blocks are shortened, and
the values depend on your dataset and hardware:

```yaml
settings:
  model_family: yolo        # yolo, rfdetr, eomt, sam3.1 (SAM 3) or detectron2
  model_type: yolo26n
  dataset: my_dataset
  task: detection
training:
  epochs: 300
  patience: 50
  imgsz: 640
  batch: 16
  cache: false
  workers: 8
  optimizer: auto
  device: "0"
  mosaic: 1.0
  fliplr: 0.5
dataset:
  prepared_dir: /path/to/datasets/my_dataset
  classes: [cat, dog]
export:
  format: onnx
  half: false
  int8: false
  nms: true
  dynamic: false
  simplify: true
clearml:
  enabled: true
roboflow:
  upload: false
  weight: best.pt
```

`settings.model_family` decides which trainer runs. `sam3.1` is the internal name
of the SAM 3 family, kept so that older configs still work.

`training.cache` accepts `false`, `true`, or `ram`. Legacy `disk` values are
changed to `false` at runtime, and matching dataset-local `.npy` image caches are
removed before training.

To start training from a saved config:

```sh
uv run yolomatic-train --config configs/my_run.yaml
```

Without `--config`, if multiple configs exist in `configs/`, a TUI selector appears.

---

## Device Selection

CUDA is preferred when available. Apple Silicon MPS and CPU fallbacks are supported. If CUDA is requested but PyTorch cannot use it, the preflight flow offers repair guidance before training starts.

| Device Value | Hardware |
|---|---|
| `"0"` | First NVIDIA GPU |
| `"0,1"` | Multi-GPU (GPU 0 and 1) |
| `"cpu"` | CPU (slow; for debugging) |
| `"mps"` | Apple Silicon |
| `"cuda"` | Any available CUDA GPU |

---

## Fine-Tuning

Fine-tuning configs bind a discovered checkpoint to a new dataset and generate a fresh training YAML. Checkpoint formats by trainer:

| Trainer | Checkpoint Format |
|---|---|
| Ultralytics YOLO | `.pt` |
| RF-DETR | `.pth` |
| SAM 3 | HuggingFace model ID or local artifact |
| EoMT | HuggingFace model ID or a run's `best` folder |
| Detectron2 | `.pth` |

Fine-tuning passes the checkpoint as `pretrain_weights` (RF-DETR) or as the `model` field (YOLO). Resume workflows pass the checkpoint as `resume` so the optimizer state is restored.

---

## ClearML Block

Add a `clearml` block to your training YAML to override global ClearML settings for a specific run:

```yaml
clearml:
  enabled: true
  project_name: "MyProject/YOLO26"
  upload_final_model: true
  log_hyperparameters: true
```

---

## Roboflow Block

Add a `roboflow` block to enable automatic post-training upload:

```yaml
roboflow:
  upload: true
  weight: best.pt
```

Credentials (`ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE`, `ROBOFLOW_PROJECT_IDS`) must be present in `.env` or the shell environment for auto-upload to succeed without a prompt.

---

## Global Settings

YOLOmatic also reads a persistent global settings file at `configs/yolomatic_settings.yaml`. This file controls defaults for ClearML, Roboflow, dataset paths, TUI verbosity, and AI provider credentials. Training configs take precedence over global settings for keys they define.

See [Settings File Reference](settings.md) for the full key-by-key reference.

Related pages: [Settings File](settings.md), [First training run](../getting-started/first-training-run.md), [RF-DETR](../guides/rf-detr.md), [Cloud upload](../guides/cloud-upload.md).
