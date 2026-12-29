---
title: "CLI commands, flags and exit codes"
description: "Every YOLOmatic command and flag: train, predict, export, prepare, benchmark, upload and more, with examples and exit codes."
---

# CLI Commands

## Command Overview

| Command | Purpose |
|---|---|
| `yolomatic` | Main interactive TUI |
| `yolomatic-train` | Train from a saved YAML config |
| `yolomatic-predict` | Run prediction with a trained YOLO, RF-DETR, Detectron2 or EoMT model |
| `yolomatic-sam` | Run SAM 3 segmentation inference |
| `yolomatic-convert` | Convert Labelbox or Ultralytics NDJSON to YOLO/COCO, including pose |
| `yolomatic-prepare` | Prepare and split datasets |
| `yolomatic-benchmark` | Benchmark checkpoints with an HTML report |
| `yolomatic-upload` | Upload or deploy checkpoints to Roboflow |
| `yolomatic-tensorboard` | Launch TensorBoard for discovered runs |
| `yolomatic-ultralytics` | Ultralytics Platform helper workflows |
| `yolomatic-export` | Export a trained model (`--weight`) to deployment formats |
| `yolomatic-augment` | Offline Albumentations augmentation wizard |

All commands are available as `uv run <command>` from the repository root, or directly after `uv tool install --python 3.12 git+https://github.com/shahabahreini/YOLOMatic@v7.0.2`.

## `yolomatic <command>`

Every tool can also be run as a subcommand of `yolomatic`, without the TUI:

```sh
yolomatic --help
yolomatic predict --weight best.pt --source images/ --mode folder
yolomatic train --config configs/my_run.yaml
yolomatic tensorboard --port 6007
```

| Command | Same as |
|---|---|
| `train` | `yolomatic-train` |
| `predict` | `yolomatic-predict` |
| `export` | `yolomatic-export` |
| `benchmark` | `yolomatic-benchmark` |
| `augment` | `yolomatic-augment` |
| `prepare` | `yolomatic-prepare` |
| `convert` | `yolomatic-convert` |
| `sam` | `yolomatic-sam` |
| `upload` | `yolomatic-upload` |
| `upload-dataset` | `yolomatic-upload-dataset` |
| `tensorboard` | `yolomatic-tensorboard` |
| `ultralytics` | `yolomatic-ultralytics` |

Global flags (before the command): `--version`, `--debug` (verbose logs and
on-screen tracebacks), `--no-color` (same as `NO_COLOR=1`), `--log-file PATH`.

### Exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | The command failed (the message explains why; details are in the log) |
| `2` | Usage error, or the TUI was started without a terminal |
| `130` | Cancelled with Ctrl+C |

### Environment variables

| Variable | Effect |
|---|---|
| `YOLOMATIC_DEBUG=1` | Same as `--debug` |
| `YOLOMATIC_LOG_DIR` | Folder for the rotating session log |
| `YOLOMATIC_ASCII=1` | Plain ASCII symbols for legacy terminals |
| `YOLOMATIC_MOUSE=1` | Mouse-wheel scrolling in menus (disables text selection) |
| `YOLOMATIC_KEYRING=0` | Keep AI API keys in the settings file instead of the OS credential store |
| `NO_COLOR=1` | Disable colors |

### Keys in the TUI

`↑↓`/`j k` move, `Enter` selects, `B`/`Esc` goes back, `Q` goes back (quits on
the main menu), `F` continues where offered, `?` shows all shortcuts, and
`Ctrl+C` cancels the current flow (quits from the main menu). Text prompts
support line editing, history and `Tab` path completion; type `:b` to go back.

---

## `yolomatic`

Launch the main interactive TUI. All primary workflows are accessible from this menu.

```sh
uv run yolomatic
# or
yolomatic
```

**TUI menu options:**

- Configure Model
- Configure Fine-Tune
- Train Model
- Predict
- Benchmark Models
- Augment Dataset
- Convert Dataset Format
- Prepare Dataset
- Upload to Roboflow
- Launch TensorBoard
- SAM Segmentation
- Ultralytics Platform

---

## `yolomatic-train`

Train from a previously saved YAML config file. If multiple configs exist in `configs/`, a selector is shown.

```sh
uv run yolomatic-train
```

The smart training router reads the config's `family` field and dispatches to the correct trainer:

- `YOLO*`, `YOLOX` → Ultralytics YOLO trainer
- `RF-DETR*` → Native RF-DETR trainer
- `SAM*` → HuggingFace SAM trainer
- `Detectron2` → Detectron2 trainer

**Runtime prompts:**

- If ClearML is not configured: continue without ClearML or cancel
- If CUDA is requested but unavailable: repair environment, fall back to CPU, or cancel

---

## `yolomatic-predict`

Run prediction on a single image or a folder of images using a trained YOLO, RF-DETR, Detectron2 or EoMT model.

```sh
uv run yolomatic-predict [--mode MODE] [--weight PATH] [--source PATH] [--conf FLOAT] [--workers INT]
```

| Flag | Default | Description |
|---|---|---|
| `--mode` | from `--source` | `single` for one image, `folder` for a folder of images |
| `--weight` | interactive | Path to a `.pt` or `.pth` file, or a trained EoMT folder; omit to use the interactive selector |
| `--source` | interactive | Image file or folder path; omit to be prompted |
| `--input-dir` | — | Alias for `--source` in folder mode |
| `--conf` | `0.25` | Confidence threshold for predictions |
| `--workers` | `1` | Number of worker processes for folder prediction; set > 1 to enable multiprocessing |

**Examples:**

```sh
# Interactive wizard
uv run yolomatic-predict

# Single image
uv run yolomatic-predict --mode single --weight runs/detect/train/weights/best.pt --source image.jpg

# Batch folder with multiprocessing
uv run yolomatic-predict --mode folder --weight runs/detect/train/weights/best.pt --source datasets/test/images --workers 4

# Higher confidence threshold
uv run yolomatic-predict --mode single --weight best.pt --source image.jpg --conf 0.5

# EoMT model (a folder)
uv run yolomatic-predict --weight runs/eomt/<date>/best --source datasets/test/images
```

---

## `yolomatic-sam`

Run SAM 3 segmentation inference. Supports auto, text-prompted, and box-prompted modes.

```sh
uv run yolomatic-sam
```

This command is wizard-only — all options are presented interactively. See [SAM 3 guide](../guides/sam.md) for authentication and mode details.

---

## `yolomatic-convert`

Convert Labelbox or Ultralytics-platform NDJSON exports to YOLO or COCO format,
including explicit YOLO Pose and COCO Pose targets. Includes concurrent image downloading.

```sh
uv run yolomatic-convert
```

Wizard-only. The wizard auto-detects whether the source is a Labelbox or Ultralytics-platform NDJSON. See [NDJSON Conversion](ndjson-conversion.md) for details.

---

## `yolomatic-prepare`

Prepare and split a dataset into train/val/test subsets using random, class-balanced, or smart-balanced strategies.

```sh
uv run yolomatic-prepare
```

Wizard-only. See [Smart Split](smart-split.md) for the splitting algorithm details.

---

## `yolomatic-benchmark`

Benchmark one or more same-task Ultralytics YOLO checkpoints or exported model
artifacts against compatible YOLO dataset groups and generate an interactive HTML report.

```sh
uv run yolomatic-benchmark
```

Wizard-only. Requires:

1. A trained, downloaded, or exported Ultralytics model artifact
2. A compatible labeled dataset with `data.yaml`; select train, valid, test, or all

See [Benchmarking guide](../guides/benchmarking.md) for the full workflow.

---

## `yolomatic-upload`

Upload YOLO checkpoints to Roboflow or deploy RF-DETR checkpoints via the RF-DETR deployment API.

```sh
uv run yolomatic-upload [--weight PATH] [--workspace SLUG] [--project-ids IDS] [--model-name NAME] [--model-type TYPE] [--version INT]
```

| Flag | Default | Description |
|---|---|---|
| `--weight` | interactive | Path to checkpoint (`best.pt`, `last.pt`). Omit for interactive selector. |
| `--workspace` | from `.env` | Roboflow workspace slug. Falls back to `ROBOFLOW_WORKSPACE` in `.env`. |
| `--project-ids` | from `.env` | Comma-separated project IDs. Falls back to `ROBOFLOW_PROJECT_IDS`. |
| `--model-name` | auto | Versionless model name to register in Roboflow. |
| `--model-type` | auto-detected | Override the Roboflow model type (e.g., `yolo26n`, `yolo26l`, `rf-detr-l`). |
| `--version` | `1` | Roboflow project version for RF-DETR deployment. |

**Examples:**

```sh
# Interactive wizard
uv run yolomatic-upload

# Direct upload with explicit args
uv run yolomatic-upload \
  --weight runs/segment/train/weights/best.pt \
  --workspace my-workspace \
  --project-ids my-project \
  --model-type yolo26l \
  --model-name train2-best
```

!!! warning "YOLO26 model type"
    YOLO26 uploads require a **size-specific** model type: `yolo26n`, `yolo26s`, `yolo26m`, `yolo26l`, or `yolo26x`. The generic `yolo26` type is not valid.

See [Cloud Upload guide](../guides/cloud-upload.md) for the full Roboflow workflow.

---

## `yolomatic-tensorboard`

Launch TensorBoard for discovered training run directories.

```sh
uv run yolomatic-tensorboard
```

Scans the project tree for TensorBoard event files and starts TensorBoard on port 6006. See [TensorBoard guide](../guides/tensorboard.md).

---

## `yolomatic-ultralytics`

Helpers for Ultralytics Platform workflows (dataset download, NDJSON export conversion).

```sh
uv run yolomatic-ultralytics
```

Wizard-only.

---

## Versioning a release

The version lives only in `pyproject.toml` (`[project].version`); the package reads it
from the installed metadata. Use uv's built-in command, which also updates `uv.lock`:

```sh
uv version --bump patch  # 7.0.0 → 7.0.1
uv version --bump minor  # 7.0.0 → 7.1.0
uv version --bump major  # 7.0.0 → 8.0.0
uv version 7.2.0         # explicit version
```

Related pages: [Quickstart](../getting-started/quickstart.md), [Configuration](configuration.md), [Cloud upload](../guides/cloud-upload.md).
