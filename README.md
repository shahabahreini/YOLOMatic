<p align="center">
  <a href="https://shahabahreini.github.io/YOLOMatic/"><img src="https://raw.githubusercontent.com/shahabahreini/YOLOMatic/main/docs/assets/readme/hero.png" alt="YOLOmatic, version 7.0. Train vision models from one terminal: YOLO26 to YOLOv8, YOLOX, RF-DETR, EoMT, SAM 3 and Detectron2. A terminal window shows the model selector with YOLO26 highlighted and a table of its five sizes." width="100%"></a>
</p>

<p align="center">
  <a href="https://github.com/shahabahreini/YOLOMatic/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/shahabahreini/YOLOMatic?label=release&color=0b5ff0"></a>
  <a href="https://www.python.org/"><img alt="Python 3.12 and 3.13" src="https://img.shields.io/badge/python-3.12%20%7C%203.13-0b5ff0"></a>
  <a href="https://github.com/shahabahreini/YOLOMatic/actions"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/shahabahreini/YOLOMatic/ci.yml?branch=main&label=ci&color=0b5ff0"></a>
  <a href="https://github.com/shahabahreini/YOLOMatic/blob/main/LICENSE.md"><img alt="Apache 2.0" src="https://img.shields.io/badge/license-Apache--2.0-0b5ff0"></a>
  <a href="https://github.com/shahabahreini/YOLOMatic/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/shahabahreini/YOLOMatic?color=0b5ff0"></a>
</p>

<p align="center">
  <a href="https://shahabahreini.github.io/YOLOMatic/"><b>Documentation</b></a> &nbsp;·&nbsp;
  <a href="#start-here"><b>Install</b></a> &nbsp;·&nbsp;
  <a href="#watch-the-showreel">Showreel</a> &nbsp;·&nbsp;
  <a href="#run-it-without-the-tui">Commands</a> &nbsp;·&nbsp;
  <a href="#frequently-asked-questions">FAQ</a> &nbsp;·&nbsp;
  <a href="https://github.com/shahabahreini/YOLOMatic/blob/main/CHANGELOG.md">Changelog</a>
</p>

<p align="center"><img src="https://raw.githubusercontent.com/shahabahreini/YOLOMatic/main/docs/assets/readme/stats.png" alt="11 model families, 5 vision tasks, 12 CLI commands, 4 annotation formats, 3 compute backends: CUDA, MPS and CPU." width="100%"></p>

# YOLOmatic

A terminal app for the whole computer-vision training loop. Pick a model from a menu, point it at a dataset, and YOLOmatic writes a training config sized for your hardware, trains it, benchmarks the result and exports it for deployment. It supports **YOLO26, YOLOv12, YOLO11, YOLOv10, YOLOv9, YOLOv8, YOLOX, RF-DETR, EoMT, SAM 3 and Detectron2**, and everything runs on your own machine.

### Start here

```sh
uv tool install --python 3.12 git+https://github.com/shahabahreini/YOLOMatic@v7.0.2
yolomatic
```

This installs the latest release from GitHub and puts `yolomatic` on your PATH. Running it opens the interactive wizard. Use the arrow keys and Enter; every screen explains its options before you pick one. New to it? The [first training run guide](https://shahabahreini.github.io/YOLOMatic/getting-started/first-training-run/) walks through a complete run, from dataset to exported model.

## Watch the showreel

<p align="center">
  <a href="https://shahabahreini.github.io/YOLOMatic/assets/showreel/yolomatic-showreel.mp4"><img src="https://raw.githubusercontent.com/shahabahreini/YOLOMatic/main/docs/assets/readme/showreel.webp" alt="40-second YOLOmatic showreel: the yolomatic command opens the model selector, the wizard steps through model family, size, dataset and profile, detection, segmentation and pose run on a street scene, and the main menu moves from dataset preparation to training, benchmarking and export." width="100%"></a>
</p>

<p align="center"><sub>Recorded with an earlier version: menus have changed since, and the install command is the one <a href="#install">below</a>. <a href="https://shahabahreini.github.io/YOLOMatic/assets/showreel/yolomatic-showreel.mp4">Watch it in full resolution with sound</a> (1080p, 40 s).</sub></p>

## At a glance

| | |
|---|---|
| **Models** | YOLO26, YOLOv12, YOLO11, YOLOv10, YOLOv9, YOLOv8, YOLOX, RF-DETR, EoMT (DINOv3), SAM 3, Detectron2 |
| **Tasks** | Detection, instance segmentation, semantic segmentation, pose, text-prompted segmentation |
| **Data** | YOLO folders, COCO JSON, Labelbox NDJSON, Ultralytics Platform NDJSON |
| **Hardware** | NVIDIA CUDA, Apple Silicon (MPS) or CPU, checked before training starts |
| **Deployment** | ONNX, TensorRT, OpenVINO, CoreML, LiteRT (TFLite), TorchScript, NCNN and more |
| **Integrations** | Roboflow, ClearML, TensorBoard, Hugging Face, Ultralytics Platform |
| **Requirements** | Python 3.12 or 3.13 on Linux, macOS or Windows |
| **Licence** | [Apache 2.0](https://github.com/shahabahreini/YOLOMatic/blob/main/LICENSE.md) |

## What it does

<p align="center"><img src="https://raw.githubusercontent.com/shahabahreini/YOLOMatic/main/docs/assets/readme/workflow.png" alt="One menu, the whole workflow. 01 Prepare data: convert NDJSON, validate and split, combine datasets, augment offline. 02 Configure and train: configure model, clone a config, fine-tune a checkpoint, train. 03 Evaluate: run prediction, benchmark models, SAM 3 segment, TensorBoard. 04 Ship: export or compile, upload weights, upload dataset, Ultralytics Platform. Each item shows its CLI command." width="100%"></p>

- **Configs written for you.** The wizard reads your dataset and your hardware, then writes a training YAML with sensible batch size, workers and device. Save it, clone it for the next dataset, or fine-tune from an existing checkpoint.
- **Checks before it spends GPU hours.** CUDA/PyTorch mismatches and missing runtime libraries are caught before training starts, with a fix or a fallback offered.
- **Datasets in any shape.** Convert Labelbox and Ultralytics Platform NDJSON to YOLO or COCO, split with class- and object-size balancing, merge datasets, and build reproducible Albumentations copies that never overwrite the last good output.
- **Labels from the tool you like.** Need to draw them first? We recommend [ZenLabel](https://superzenic.com/products/zenlabel), a desktop annotation app (paid, 7-day trial) that opens and exports YOLO and COCO datasets. See [labelling images](https://shahabahreini.github.io/YOLOMatic/guides/datasets/#labelling-images).
- **Benchmarks you can read.** Compare checkpoints and exports on mAP@50, mAP@50:95, F1, precision and recall, with per-image rankings by object size and an interactive HTML report with UMAP embeddings.

## Model families and tasks

<p align="center"><img src="https://raw.githubusercontent.com/shahabahreini/YOLOMatic/main/docs/assets/readme/models.png" alt="Detection: yolo26, yolov12, yolov11, yolov10, yolov9, yolov8, yolox, rfdetr, detectron2. Segmentation: yolo26-seg, yolo26-sem (semantic), yolov11-seg, yolov9-seg, yolov8-seg, rfdetr-seg, eomt-seg, eomt-sem (semantic), detectron2-seg, sam3 (text prompts). Pose: yolo26-pose, yolov11-pose, yolov8-pose, rfdetr-pose (preview). Data in: YOLO folders, COCO JSON, Labelbox NDJSON, Ultralytics NDJSON. Runs on NVIDIA CUDA, Apple Silicon MPS, CPU." width="100%"></p>

Pretrained weights download on first use. The [models guide](https://shahabahreini.github.io/YOLOMatic/guides/models/) covers which family suits which job, and the [RF-DETR](https://shahabahreini.github.io/YOLOMatic/guides/rf-detr/), [EoMT](https://shahabahreini.github.io/YOLOMatic/guides/eomt/) and [SAM 3](https://shahabahreini.github.io/YOLOMatic/guides/sam/) guides cover their specifics.

## Install

The base install trains, predicts and benchmarks. Add extras for the features you need:

```sh
uv tool install --python 3.12 "yolomatic[export,sam] @ git+https://github.com/shahabahreini/YOLOMatic@v7.0.2"
```

| Extra | Adds |
|---|---|
| `export` | ONNX, OpenVINO, NCNN, TensorFlow and CoreML export |
| `tensorrt` | TensorRT engines (NVIDIA GPUs on Linux and Windows) |
| `sam` | SAM 3 fine-tuning and segmentation |
| `eomt` | EoMT (DINOv3) training and prediction. Added after 7.0.2 |
| `clearml` | ClearML experiment tracking |
| `viz` | UMAP embeddings in benchmark reports (PCA is used without it) |
| `all` | Everything above |

See the [install guide](https://shahabahreini.github.io/YOLOMatic/getting-started/install/) for CUDA setup and platform notes.

## Run it without the TUI

`yolomatic` on its own opens the main menu. Each step also has its own command. The scriptable ones take flags and run without prompts, which suits servers and CI; the others open that step's wizard directly.

```sh
yolomatic train --config configs/my_run.yaml
yolomatic predict --weight runs/detect/train/weights/best.pt --source images/
yolomatic export --weight runs/detect/train/weights/best.pt
yolomatic prepare --source exports/labels.ndjson --format "YOLO Detection" --smart-split
yolomatic tensorboard --port 6006
```

| Command | Does | Mode |
|---|---|---|
| `train` | Train from a saved config | Scriptable |
| `predict` | Run inference on an image or folder | Scriptable |
| `export` | Export a trained model to deployment formats | Takes `--weight`, then asks for the format |
| `prepare` | Validate, convert and split a dataset | Scriptable |
| `upload`, `upload-dataset` | Upload weights or a dataset to Roboflow | Scriptable |
| `ultralytics` | Ultralytics Platform helpers | Scriptable |
| `tensorboard` | Launch TensorBoard | Scriptable |
| `benchmark` | Benchmark and compare models on a dataset | Wizard |
| `augment` | Offline Albumentations augmentation | Wizard |
| `convert` | Convert NDJSON exports to YOLO / COCO | Wizard |
| `sam` | SAM 3 segmentation | Wizard |

Run `yolomatic <command> --help` for options. Exit codes: `0` success, `1` failure, `2` usage error or no terminal, `130` cancelled with Ctrl+C. Full reference: [CLI commands](https://shahabahreini.github.io/YOLOMatic/reference/cli-commands/).

## Inside the terminal

<p align="center"><img src="https://raw.githubusercontent.com/shahabahreini/YOLOMatic/main/docs/assets/demo.gif" alt="Terminal recording of the YOLOmatic wizard." width="100%"></p>

| Configure a model | Smart dataset split |
|---|---|
| ![Configure model wizard](https://raw.githubusercontent.com/shahabahreini/YOLOMatic/main/docs/assets/screenshots/wizard-configure-model.png) | ![Smart split wizard](https://raw.githubusercontent.com/shahabahreini/YOLOMatic/main/docs/assets/screenshots/wizard-smart-split.png) |

## How it compares

| | YOLOmatic | Ultralytics CLI | Roboflow | Hosted YOLO tools |
|---|---|---|---|---|
| Interactive terminal wizard | Yes | Limited | Web UI | Web UI |
| Native RF-DETR training | Yes | No | Deploy focused | Varies |
| EoMT, SAM 3 and Detectron2 | Yes | No | Limited | Varies |
| Hardware-aware config generation | Yes | Manual | Abstracted | Abstracted |
| NDJSON to YOLO / COCO conversion | Yes | No | Import focused | Varies |
| Local benchmark HTML reports | Yes | Partial metrics | Hosted analytics | Varies |
| Fully local workflow | Yes | Yes | No | No |

More detail on the [comparison page](https://shahabahreini.github.io/YOLOMatic/comparison/).

## Frequently asked questions

**Do I need a GPU?**
No. A CUDA GPU is recommended for training, but Apple Silicon (MPS) and CPU work too. If PyTorch cannot see a GPU that is present, YOLOmatic says so before training and offers a repair path or a CPU fallback.

**Is it only for YOLO?**
No. RF-DETR, EoMT, SAM 3 and Detectron2 are trained natively, not through a YOLO wrapper.

**Does my data leave my machine?**
Not unless you ask it to. Training, benchmarking and export run locally; Roboflow, ClearML and Ultralytics Platform are used only when you choose them.

**Can it convert my Labelbox export?**
Yes. Labelbox and Ultralytics Platform NDJSON convert to YOLO or COCO with concurrent image downloads. Ultralytics pose exports keep their keypoints.

**Can I use it in CI?**
Yes. Training (including its export step), prediction, dataset preparation and uploads all have [scriptable commands](#run-it-without-the-tui) that take flags and return stable exit codes.

More answers in the [full FAQ](https://shahabahreini.github.io/YOLOMatic/faq/).

## Under the hood

<details>
<summary><b>Development setup, releasing, citation, licence</b></summary>

<br>

**Develop from source**

```sh
git clone https://github.com/shahabahreini/YOLOMatic.git
cd YOLOMatic
uv sync
uv run yolomatic
```

See [CONTRIBUTING.md](https://github.com/shahabahreini/YOLOMatic/blob/main/CONTRIBUTING.md) for tests and style.

**Release.** Bump the version with `uv version --bump patch` (or `minor` / `major`), then push a `vX.Y.Z` tag that points to a commit already on `main`. GitHub Actions checks that the tag matches the package version, then publishes the wheel and source archive to a GitHub release. PyPI publishing is opt-in: set the repository variable `PUBLISH_TO_PYPI=true` after adding a PyPI trusted publisher.

**README images.** The panels above are HTML in [`.github/readme/`](https://github.com/shahabahreini/YOLOMatic/tree/main/.github/readme), rendered to PNG with `.github/readme/render.sh`.

**Cite.** GitHub's *Cite this repository* button reads [`CITATION.cff`](https://github.com/shahabahreini/YOLOMatic/blob/main/CITATION.cff); BibTeX is in [`CITATION.bib`](https://github.com/shahabahreini/YOLOMatic/blob/main/CITATION.bib).

**Licence.** [Apache 2.0](https://github.com/shahabahreini/YOLOMatic/blob/main/LICENSE.md).

**Thanks.** YOLOmatic builds on Ultralytics, RF-DETR, EoMT, SAM and Hugging Face Transformers, Detectron2, PyTorch, Albumentations, ClearML, TensorBoard, Roboflow and MkDocs Material.

</details>
