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
| `yolomatic-upload-dataset` | Check a dataset and upload it to Roboflow |
| `yolomatic-tensorboard` | Launch TensorBoard for discovered runs |
| `yolomatic-ultralytics` | Ultralytics Platform helper workflows |
| `yolomatic-export` | Export a trained YOLO model (`--weight`) to deployment formats |
| `yolomatic-augment` | Offline Albumentations augmentation wizard |

All commands are available as `uv run <command>` from the repository root, or directly after `uv tool install --python 3.12 git+https://github.com/shahabahreini/YOLOMatic@v7.1.0`.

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

**TUI menu:**

| Section | Items |
|---|---|
| Configure & Train | Configure Model, Clone Config, Configure Fine-Tune, Train Model |
| Evaluate & Monitor | Run Prediction, Launch TensorBoard, Benchmark Models, SAM Segment |
| Datasets & Deployment | Export / Compile Model, Prepare / Split Dataset, Convert Dataset Format, Combine Datasets, Augment Dataset, Ultralytics Platform, Upload to Roboflow |
| Maintenance | Settings, Check for Updates, About YOLOmatic, Exit |

---

## `yolomatic-train`

Train from a saved YAML config. Without `--config`, a selector lists the files in `configs/`.

```sh
uv run yolomatic-train [--config PATH]
```

The smart training router reads the config's `settings.model_family` value and dispatches to the correct trainer:

- `yolo` → Ultralytics YOLO trainer (YOLOX included)
- `rfdetr` → native RF-DETR trainer
- `eomt` → EoMT trainer (Hugging Face Transformers)
- `sam3.1` → SAM 3 trainer (Hugging Face Transformers)
- `detectron2` → Detectron2 trainer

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
# Guided wizard
uv run yolomatic-prepare

# With flags, for scripts
uv run yolomatic-prepare --source exports/labels.ndjson --format "YOLO Detection" --smart-split
```

| Flag | Description |
|---|---|
| `--source` | Dataset folder, or a Labelbox or Ultralytics `.ndjson` file |
| `--format` | `YOLO Detection`, `YOLO Segmentation`, `YOLO Semantic`, `YOLO Pose`, `COCO` or `COCO Pose` |
| `--output-root`, `--slug` | Where the versioned output goes, and its name |
| `--train`, `--val`, `--test` | Split ratios |
| `--seed` | Makes the split repeatable |
| `--smart-split` | Balance classes, object sizes, background images and object density |
| `--split-strategy` | `class_balanced` or `smart_balanced`; overrides `--smart-split` |
| `--max-workers` | Parallel image downloads |
| `--multiprocessing` | Use worker processes to read Ultralytics NDJSON |
| `--overwrite` | Replace an existing output |

See [Smart Split](smart-split.md) for the splitting algorithm details.

---

## `yolomatic-export`

Export a trained Ultralytics YOLO checkpoint. The format and its options are chosen in the terminal.

```sh
uv run yolomatic-export [--weight best.pt]
```

See the [Export guide](../guides/export.md) for formats and options.

---

## `yolomatic-augment`

Create an augmented copy of a dataset. Wizard-only. See the [Augmentation guide](../guides/augmentation.md).

```sh
uv run yolomatic-augment
```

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
uv run yolomatic-upload [--dataset DIR] [--weight PATH] [--workspace SLUG] [--project-ids IDS] [--model-name NAME] [--model-type TYPE] [--version INT]
```

| Flag | Default | Description |
|---|---|---|
| `--weight` | interactive | Path to checkpoint (`best.pt`, `last.pt`). Omit for interactive selector. |
| `--dataset` | — | Upload a dataset folder instead of a model. |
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

## `yolomatic-upload-dataset`

Check a dataset and upload it to Roboflow. Without flags it asks for what it needs.

```sh
uv run yolomatic-upload-dataset --dataset datasets/my_dataset --project my-project --yes
```

The API key is read from `ROBOFLOW_API_KEY`. Large datasets are sent as zip batches;
use `--no-zip` to send single images. Run it with `--help` for the batch, retry and
timeout options.

---

## `yolomatic-tensorboard`

Launch TensorBoard for discovered training run directories.

```sh
uv run yolomatic-tensorboard [--port PORT] [--logdir DIR]
```

Scans the project tree for TensorBoard event files and starts TensorBoard on port 6006, or on `--port`. `--logdir` opens one folder and skips the picker. See [TensorBoard guide](../guides/tensorboard.md).

---

## `yolomatic-ultralytics`

Helpers for [Ultralytics Platform](https://platform.ultralytics.com/) workflows. Set `ULTRALYTICS_API_KEY` first. Without a subcommand, a wizard opens.

| Subcommand | Does |
|---|---|
| `list-datasets`, `list-projects`, `list-models` | List what is in your account |
| `download-dataset` | Download a dataset export and prepare it locally |
| `package-dataset` | Zip a prepared dataset without uploading it |
| `upload-dataset` | Zip and upload a prepared dataset |
| `download-model` | Download model files |
| `uri-helper` | Explain `ul://` dataset addresses for training |

```sh
uv run yolomatic-ultralytics download-dataset --help
```

---

## Versioning a release

The version lives only in `pyproject.toml` (`[project].version`); the package reads it
from the installed metadata. Use uv's built-in command, which also updates `uv.lock`:

```sh
uv version --bump patch  # 7.1.0 → 7.1.1
uv version --bump minor  # 7.1.0 → 7.2.0
uv version --bump major  # 7.1.0 → 8.0.0
uv version 7.2.0         # explicit version
```

Related pages: [Quickstart](../getting-started/quickstart.md), [Configuration](configuration.md), [Cloud upload](../guides/cloud-upload.md).
