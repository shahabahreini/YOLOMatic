---
title: "Supported models: YOLO26 to YOLOv8, RF-DETR, SAM"
description: "Complete reference for YOLOmatic model families, benchmarks, task support, and model selection recommendations."
---

# Model Support Reference

> Complete reference for all model families supported by YOLOmatic — architectures, benchmarks, task support, and selection guidance.

**YOLOmatic Version:** 7.0.2
**Last Updated:** December 29, 2026

---

## Table of Contents

1. [Quick Comparison](#quick-comparison)
2. [Benchmark Compatibility](#benchmark-compatibility)
3. [RF-DETR](#rf-detr)
4. [YOLO26](#yolo26)
5. [YOLOv12](#yolov12)
6. [YOLO11](#yolo11)
7. [YOLOv10](#yolov10)
8. [YOLOv9](#yolov9)
9. [YOLOv8](#yolov8)
10. [YOLOX](#yolox)
11. [EoMT (DINOv3)](#eomt-dinov3)
12. [SAM 3](#sam-3)
13. [Detectron2](#detectron2)
14. [Model Selection Recommendations](#model-selection-recommendations)
15. [Supported Tasks](#supported-tasks)
16. [Architecture Evolution](#architecture-evolution)
17. [Performance Comparison Summary](#performance-comparison-summary)
18. [Roboflow Upload Notes](#roboflow-upload-notes)
19. [References](#references)

---

## Quick Comparison

Figures were copied on December 29, 2026 from the [Ultralytics model pages](https://docs.ultralytics.com/models/),
the [RF-DETR README](https://github.com/roboflow/rf-detr) and the [YOLOX README](https://github.com/Megvii-BaseDetection/YOLOX).

Ultralytics times are for one image: "CPU" is ONNX Runtime on 8 AMD EPYC 9655 cores, and "GPU" is
TensorRT FP16 on an NVIDIA RTX PRO 6000. RF-DETR times are from an NVIDIA T4 and YOLOX times from a V100,
so speeds can only be compared within one source.

| Family | Best Variant mAP | Smallest (Params) | Edge Optimized | Production Ready |
|---|---|---|---|---|
| **RF-DETR** | 60.1 (2XLarge) | 7.4M (Atto) | Yes | Yes |
| **YOLO26** | 57.5 (x) | 2.4M (n) | Yes | Yes |
| **YOLOv12** | 55.2 (x) | 2.6M (n) | No | No |
| **YOLO11** | 54.7 (x) | 2.6M (n) | Yes | Yes |
| **YOLOv10** | 54.4 (X) | — | Yes | Yes |
| **YOLOv9** | 55.6 (e) | 2.0M (t) | Yes | Yes |
| **YOLOv8** | 53.9 (x) | 3.2M (n) | Yes | Yes |
| **YOLOX** | 51.1 (X) | 9.0M (S) | Yes | Yes |

---

## Benchmark Compatibility

The **Benchmark & Vector Analysis** feature (`Evaluate & Monitor -> Benchmark Models` or `uv run yolomatic-benchmark`) supports Ultralytics YOLO checkpoints and exported model artifacts that can be loaded by `ultralytics.YOLO`, including `.pt`, ONNX, TensorRT `.engine`, TorchScript, OpenVINO, TFLite, and other standard Ultralytics export targets. Task type (detection vs. segmentation) is auto-detected at runtime.

| Artifact Type | Benchmark Support |
|---|---|
| YOLO detection checkpoint/export | Supported - Bounding-box IoU metrics |
| YOLO segmentation checkpoint/export | Supported - Pixel-level mask IoU metrics |
| ONNX / TensorRT / OpenVINO / other Ultralytics exports | Supported when the local runtime dependencies can execute the export |
| RF-DETR (`.pth`) | Not yet supported — use YOLO weights |
| SAM 3 (HuggingFace) | Not yet supported — use dedicated SAM inference |
| Detectron2 (`.pth`) | Not yet supported |
| EoMT (folder) | Not yet supported |

Annotation format: COCO JSON (`_annotations.coco.json`). Roboflow export with COCO preset is directly compatible. YOLOmatic also includes a Labelbox NDJSON to COCO converter to assist with preparing custom validation sets.

---

## RF-DETR

**Status:** Supported
**Focus:** Real-time transformer detection and segmentation
**Trainer:** Native `rfdetr` (not Ultralytics)

RF-DETR configs use the native RF-DETR trainer. Fresh training instantiates the selected model class without a local checkpoint so RF-DETR can automatically download and cache the official pretrained weights. Fine-tuning passes the selected `.pth` checkpoint as `pretrain_weights`; resume flows pass it as `resume`.

### Detection Variants

| Model | Class | mAP 50-95 | Latency T4 TensorRT (ms) | Params (M) | Resolution | License |
|---|---|---:|---:|---:|---:|---|
| RF-DETR-Atto | `RFDETRAtto` | 30.5 | 1.0 | 7.4 | 380 | PML-1.0 |
| RF-DETR-Femto | `RFDETRFemto` | 37.8 | 1.4 | 7.9 | 384 | PML-1.0 |
| RF-DETR-Pico | `RFDETRPico` | 41.6 | 1.7 | 8.4 | 560 | PML-1.0 |
| RF-DETR-Nano | `RFDETRNano` | 48.4 | 2.3 | 30.5 | 384 | Apache-2.0 |
| RF-DETR-Small | `RFDETRSmall` | 53.0 | 3.5 | 32.1 | 512 | Apache-2.0 |
| RF-DETR-Medium | `RFDETRMedium` | 54.7 | 4.4 | 33.7 | 576 | Apache-2.0 |
| RF-DETR-Large | `RFDETRLarge` | 56.5 | 6.8 | 33.9 | 704 | Apache-2.0 |
| RF-DETR-XLarge | `RFDETRXLarge` | 58.6 | 11.5 | 126.4 | 700 | PML-1.0 |
| RF-DETR-2XLarge | `RFDETR2XLarge` | 60.1 | 17.2 | 126.9 | 880 | PML-1.0 |

### Segmentation Variants

YOLOmatic also exposes RF-DETR segmentation classes from Nano through 2XLarge. These use task-specific default resolutions from the RF-DETR package and output `.pth` checkpoints discoverable by the prediction and Roboflow deployment flows.

| Model | Class | mAP mask 50-95 | Latency T4 TensorRT (ms) | Params (M) | Resolution | License |
|---|---|---:|---:|---:|---:|---|
| RF-DETR-Seg-Nano | `RFDETRSegNano` | 40.3 | 3.4 | 33.6 | 312 | Apache-2.0 |
| RF-DETR-Seg-Small | `RFDETRSegSmall` | 43.1 | 4.4 | 33.7 | 384 | Apache-2.0 |
| RF-DETR-Seg-Medium | `RFDETRSegMedium` | 45.3 | 5.9 | 35.7 | 432 | Apache-2.0 |
| RF-DETR-Seg-Large | `RFDETRSegLarge` | 47.1 | 8.8 | 36.2 | 504 | Apache-2.0 |
| RF-DETR-Seg-XLarge | `RFDETRSegXLarge` | 48.8 | 13.5 | 38.1 | 624 | Apache-2.0 |
| RF-DETR-Seg-2XLarge | `RFDETRSeg2XLarge` | 49.9 | 21.8 | 38.6 | 768 | Apache-2.0 |

RF-DETR also ships a preview keypoint/pose model, `RFDETRKeypointPreview` (`RF-DETR-Keypoint`, default resolution 640, Apache-2.0). Pose training requires COCO keypoint JSON; YOLO pose datasets are auto-converted to a cached COCO manifest.

RF-DETR Plus (Atto, Femto, Pico, XLarge, 2XLarge) detection models require the `rfdetr[plus]` dependency extra and use PML-1.0 model licensing.

---

## YOLO26

**Status:** Latest (2026-01-14)
**Focus:** Edge deployment and end-to-end NMS-free inference

### Key Features

- **End-to-End NMS-Free Inference** — predictions generated directly without post-processing NMS
- **Faster CPU Inference** — 5.5 ms for YOLO26n against 8.7 ms for YOLO11n on the same machine
- **DFL Removal** — simplifies export and expands edge compatibility
- **MuSGD Optimizer** — hybrid SGD + Muon optimizer inspired by LLM training breakthroughs
- **ProgLoss + STAL** — improved loss functions for better accuracy, especially on small objects
- **Task Support** — Detection, Segmentation, Classification, Pose, OBB

### Detection Performance (COCO val2017)

| Model | mAP 50-95 | mAP 50-95 (end-to-end) | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26n | 40.9 | 40.1 | 5.49 ± 0.03 | 0.447 ± 0.001 | 2.4 | 5.5 |
| YOLO26s | 48.6 | 47.8 | 15.83 ± 0.06 | 0.592 ± 0.001 | 9.5 | 20.9 |
| YOLO26m | 53.1 | 52.5 | 47.82 ± 0.11 | 0.924 ± 0.009 | 20.4 | 68.4 |
| YOLO26l | 55.0 | 54.4 | 59.54 ± 0.17 | 1.251 ± 0.012 | 24.8 | 86.8 |
| YOLO26x | 57.5 | 56.9 | 125.82 ± 0.19 | 1.859 ± 0.022 | 55.7 | 194.4 |

### Segmentation Performance (COCO val2017)

| Model | mAP box 50-95 | mAP mask 50-95 | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26n-seg | 40.6 | 34.3 | 8.92 ± 0.24 | 0.506 ± 0.001 | 2.7 | 9.3 |
| YOLO26s-seg | 48.2 | 40.4 | 26.06 ± 0.16 | 0.669 ± 0.001 | 10.4 | 34.5 |
| YOLO26m-seg | 53.1 | 44.3 | 81.33 ± 0.10 | 1.170 ± 0.023 | 23.6 | 121.7 |
| YOLO26l-seg | 55.2 | 45.9 | 92.02 ± 0.36 | 1.511 ± 0.014 | 28.0 | 140.1 |
| YOLO26x-seg | 57.2 | 47.3 | 197.15 ± 0.39 | 2.274 ± 0.030 | 62.8 | 314.0 |

### Semantic Segmentation Performance (Cityscapes, 1024×2048)

| Model | mIoU | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|
| YOLO26n-sem | 78.3 | 52.33 ± 0.13 | 0.672 ± 0.006 | 1.6 | 23.8 |
| YOLO26s-sem | 80.8 | 112.10 ± 0.16 | 1.041 ± 0.014 | 6.5 | 91.0 |
| YOLO26m-sem | 82.0 | 267.82 ± 0.61 | 1.929 ± 0.020 | 14.3 | 305.5 |
| YOLO26l-sem | 82.9 | 332.82 ± 0.60 | 2.567 ± 0.003 | 17.8 | 388.2 |
| YOLO26x-sem | 83.6 | 695.97 ± 1.52 | 5.004 ± 0.073 | 40.1 | 866.9 |

### Pose Performance (COCO Keypoints)

| Model | mAPpose 50-95 | mAPpose 50 | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26n-pose | 56.9 | 83.1 | 7.16 ± 0.23 | 0.448 ± 0.001 | 2.9 | 7.6 |
| YOLO26s-pose | 62.9 | 86.7 | 17.67 ± 0.11 | 0.591 ± 0.004 | 10.4 | 24.1 |
| YOLO26m-pose | 68.8 | 89.6 | 48.92 ± 1.66 | 0.964 ± 0.007 | 21.5 | 73.3 |
| YOLO26l-pose | 70.3 | 90.6 | 61.87 ± 0.16 | 1.298 ± 0.002 | 25.9 | 91.7 |
| YOLO26x-pose | 71.7 | 91.0 | 129.20 ± 0.75 | 1.926 ± 0.015 | 57.6 | 202.3 |

---

## YOLOv12

**Status:** Community Model (2025 Early)
**Focus:** High accuracy through attention mechanisms

**Note:** Ultralytics recommends YOLO11 or YOLO26 for production workloads due to training instability and higher memory consumption.

### Key Features

- **Area Attention Mechanism** — efficient large receptive field processing
- **R-ELAN** — Residual Efficient Layer Aggregation Networks for better feature aggregation
- **FlashAttention Support** — optional memory-efficient attention implementation
- **Task Support** — Detection, Segmentation, Classification, Pose, OBB

### Detection Performance (COCO val2017)

| Model | mAP 50-95 | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|
| YOLO12n | 40.6 | 10.8 | 0.809 | 2.6 | 7.5 |
| YOLO12s | 48.0 | 21.01 | 1.172 | 9.3 | 23.3 |
| YOLO12m | 52.5 | 57.08 | 1.57 | 20.2 | 70.7 |
| YOLO12l | 53.7 | 79.33 | 2.655 | 26.4 | 95.4 |
| YOLO12x | 55.2 | 156.88 | 3.378 | 59.1 | 208.9 |

Ultralytics publishes detection weights only, so YOLOmatic does not offer YOLO12 segmentation.

---

## YOLO11

**Status:** Stable (2024-09-10)
**Focus:** Balanced accuracy and performance

### Key Features

- **Enhanced Feature Extraction** — improved backbone and neck architecture
- **Optimized Efficiency** — refined architectural designs and training pipelines
- **Greater Accuracy with Fewer Parameters** — 22% fewer params than YOLOv8m with higher mAP
- **Edge Deployment Ready** — seamlessly deployable across various environments
- **Task Support** — Detection, Segmentation, Classification, Pose, OBB

### Detection Performance (COCO val2017)

| Model | mAP 50-95 | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|
| YOLO11n | 39.5 | 8.66 ± 0.33 | 0.399 ± 0.001 | 2.6 | 6.5 |
| YOLO11s | 47.0 | 19.01 ± 0.10 | 0.523 ± 0.002 | 9.4 | 21.6 |
| YOLO11m | 51.5 | 48.47 ± 1.59 | 0.898 ± 0.006 | 20.1 | 68.1 |
| YOLO11l | 53.4 | 60.03 ± 1.83 | 1.269 ± 0.009 | 25.3 | 87.2 |
| YOLO11x | 54.7 | 127.95 ± 1.28 | 1.854 ± 0.025 | 56.9 | 195.3 |

### Segmentation Performance (COCO val2017)

| Model | mAP box 50-95 | mAP mask 50-95 | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n-seg | 38.9 | 32.0 | 12.16 ± 0.41 | 0.435 ± 0.002 | 2.9 | 9.8 |
| YOLO11s-seg | 46.6 | 37.8 | 26.79 ± 0.86 | 0.558 ± 0.004 | 10.1 | 33.1 |
| YOLO11m-seg | 51.5 | 41.5 | 79.33 ± 0.15 | 1.086 ± 0.002 | 22.4 | 113.3 |
| YOLO11l-seg | 53.4 | 42.9 | 91.00 ± 0.21 | 1.471 ± 0.015 | 27.6 | 132.4 |
| YOLO11x-seg | 54.7 | 43.8 | 189.46 ± 0.73 | 2.232 ± 0.023 | 62.1 | 296.7 |

### Pose Performance (COCO Keypoints)

| Model | mAPpose 50-95 | mAPpose 50 | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n-pose | 50.0 | 81.0 | 9.93 ± 0.04 | 0.406 ± 0.001 | 2.9 | 7.5 |
| YOLO11s-pose | 58.9 | 86.3 | 20.24 ± 0.09 | 0.521 ± 0.003 | 9.9 | 23.2 |
| YOLO11m-pose | 64.9 | 89.4 | 51.82 ± 0.15 | 0.944 ± 0.008 | 20.9 | 71.5 |
| YOLO11l-pose | 66.1 | 89.9 | 61.48 ± 2.06 | 1.306 ± 0.008 | 26.1 | 90.6 |
| YOLO11x-pose | 69.5 | 91.1 | 133.27 ± 0.64 | 1.936 ± 0.015 | 58.8 | 203.1 |

---

## YOLOv10

**Status:** Stable
**Focus:** End-to-end NMS-free inference pioneer

| Model | mAP 50-95 | FLOPs (G) | CPU (ms) | GPU (ms) |
|---|---:|---:|---:|---:|
| YOLOv10-N | 38.5 | 6.7 | 9.08 | 0.433 |
| YOLOv10-S | 46.3 | 21.6 | 17.32 | 0.575 |
| YOLOv10-M | 51.1 | 59.1 | 41.81 | 0.952 |
| YOLOv10-B | 52.5 | 92.0 | 64.4 | 1.089 |
| YOLOv10-L | 53.2 | 120.3 | 83.23 | 1.303 |
| YOLOv10-X | 54.4 | 160.4 | 119.55 | 1.705 |

**Tasks:** Detection only.

---

## YOLOv9

**Status:** Stable
**Focus:** Extended feature optimization

| Model | mAP 50-95 | mAP 50 | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|
| YOLOv9t | 38.3 | 53.1 | 2.0 | 7.7 |
| YOLOv9s | 46.8 | 63.4 | 7.2 | 26.7 |
| YOLOv9m | 51.4 | 68.1 | 20.1 | 76.8 |
| YOLOv9c | 53.0 | 70.2 | 25.5 | 102.8 |
| YOLOv9e | 55.6 | 72.8 | 58.1 | 192.5 |

### Segmentation Performance

| Model | mAP box 50-95 | mAP mask 50-95 | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|
| YOLOv9c-seg | 52.4 | 42.2 | 27.9 | 159.4 |
| YOLOv9e-seg | 55.1 | 44.3 | 60.5 | 248.4 |

**Tasks:** Detection (t/s/m/c/e) and segmentation (c/e only; no other sizes are published).

---

## YOLOv8

**Status:** Stable
**Focus:** Production-tested stability

### Detection Performance

| Model | mAP 50-95 | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|
| YOLOv8n | 37.3 | 9.54 | 0.328 | 3.2 | 8.7 |
| YOLOv8s | 44.9 | 20.86 | 0.492 | 11.2 | 28.6 |
| YOLOv8m | 50.2 | 52.42 | 0.836 | 25.9 | 78.9 |
| YOLOv8l | 52.9 | 101.19 | 1.295 | 43.7 | 165.1 |
| YOLOv8x | 53.9 | 164.01 | 1.744 | 68.2 | 257.8 |

### Segmentation Performance

| Model | mAP box 50-95 | mAP mask 50-95 | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n-seg | 36.7 | 30.5 | 12.58 | 0.359 | 3.4 | 12.0 |
| YOLOv8s-seg | 44.6 | 36.8 | 29.36 | 0.579 | 11.8 | 40.1 |
| YOLOv8m-seg | 49.9 | 40.8 | 69.19 | 0.984 | 27.3 | 104.5 |
| YOLOv8l-seg | 52.3 | 42.6 | 130.4 | 1.557 | 46.0 | 210.4 |
| YOLOv8x-seg | 53.4 | 43.4 | 204.4 | 2.048 | 71.8 | 328.4 |

### Pose Performance (COCO Keypoints)

| Model | mAPpose 50-95 | mAPpose 50 | CPU (ms) | GPU (ms) | Params (M) | FLOPs (B) |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n-pose | 50.4 | 80.1 | 9.93 | 0.351 | 3.3 | 9.2 |
| YOLOv8s-pose | 60.0 | 86.2 | 22.7 | 0.524 | 11.6 | 30.2 |
| YOLOv8m-pose | 65.0 | 88.8 | 54.72 | 0.874 | 26.4 | 81.0 |
| YOLOv8l-pose | 67.6 | 90.0 | 104.33 | 1.318 | 44.5 | 168.5 |
| YOLOv8x-pose | 69.2 | 90.2 | 166.15 | 1.823 | 69.5 | 263.2 |

**Tasks:** Detection, Segmentation, Classification, Pose, OBB.

---

## YOLOX

**Status:** Stable
**Focus:** Decoupled head architecture

| Model | mAP 50-95 | Params (M) | FLOPs (G) | V100 (ms) |
|---|---:|---:|---:|---:|
| YOLOX-S | 40.5 | 9.0 | 26.8 | 9.8 |
| YOLOX-M | 46.9 | 25.3 | 73.8 | 12.3 |
| YOLOX-L | 49.7 | 54.2 | 155.6 | 14.5 |
| YOLOX-X | 51.1 | 99.1 | 281.9 | 17.3 |

**Tasks:** Detection only.

---

## EoMT (DINOv3)

**Status:** Supported, with the `eomt` extra
**Focus:** High-quality instance and semantic masks from a DINOv3 ViT-L backbone

| Model | Task | Input size | Published score | Params (M) |
|---|---|---:|---|---:|
| EoMT-L-640-seg | Instance | 640 | 45.9 mask mAP (COCO) | 315 |
| EoMT-L-1280-seg | Instance | 1280 | 49.9 mask mAP (COCO) | 315 |
| EoMT-L-512-sem | Semantic | 512 | 59.5 mIoU (ADE20K) | 315 |

It needs mask labels and much more memory than YOLO. See the [EoMT guide](eomt.md).

---

## SAM 3

**Status:** Supported, with the `sam` extra
**Focus:** Open-vocabulary segmentation (Segment Anything Model)
**Provider:** Meta / HuggingFace (gated model)

| Model | HuggingFace ID | Params (B) |
|---|---|---:|
| SAM 3 | `facebook/sam3` | 0.848 |

SAM 3.1 is not offered. Meta publishes its weights only for its own code, not in a format Transformers can load.

**Capabilities:**

- Segment everything
- Segment by text concept
- Segment from boxes, such as YOLO detections
- Fine-tune on custom COCO-format datasets

**Requirements:** Meta's approval on HuggingFace, and a token (`HF_TOKEN`).

**Outputs:** PNG overlays, COCO JSON annotations, YOLO segmentation `.txt` files.

---

## Detectron2

**Status:** Supported
**Focus:** COCO-format detection and instance segmentation
**Provider:** Facebook Research

| Model | Task | Backbone |
|---|---|---|
| Faster R-CNN R50-FPN 3x | Detection | ResNet-50 + FPN |
| RetinaNet R50-FPN 3x | Detection | ResNet-50 + FPN |
| Mask R-CNN R50-FPN 3x | Segmentation | ResNet-50 + FPN |

Detectron2 training uses COCO-format annotations and integrates with ClearML for experiment tracking.

---

## Model Selection Recommendations

### Use RF-DETR When:

- Need highest possible mAP (60.1 with 2XLarge)
- Transformer-based real-time detection is desired
- Working with high-resolution inputs
- Server-side deployment with adequate compute

### Use YOLO26 When:

- Deploying on edge devices (CPU-only)
- Need maximum inference speed
- Memory is constrained
- Working with IoT, robotics, aerial imagery

### Use YOLOv12 When:

- Researching attention mechanisms
- Benchmarking new architectures
- GPU resources available for training stability
- Production deployments (not recommended)

### Use YOLO11 When:

- Need production-ready stability
- Balance between speed and accuracy is needed
- Training stability is critical
- Deploying across varied environments

### Use YOLOv10 or Earlier When:

- Legacy system compatibility required
- Specific pre-trained models unavailable in newer versions
- Consistent behavior with existing pipelines needed

### Use EoMT When:

- Mask quality matters more than speed or model size
- Your dataset has polygon or mask labels
- You have about 11 GB of memory or more for training at 640px

### Use SAM 3 When:

- Need open-vocabulary segmentation (no predefined classes)
- Upgrading detection datasets to segmentation masks
- Exploratory annotation and pseudo-label generation
- Text-prompted concept segmentation

### Use Detectron2 When:

- Working with Faster R-CNN, RetinaNet, or Mask R-CNN architectures
- Need COCO-format training with established baselines
- Integration with the Detectron2 ecosystem

---

## Supported Tasks

| Task | Description | Supported Families |
|---|---|---|
| **Detection** | Identify and localize objects in images | RF-DETR, YOLO26, YOLOv12, YOLO11, YOLOv10, YOLOv9, YOLOv8, YOLOX, Detectron2 |
| **Segmentation** | Detect objects and delineate their boundaries | RF-DETR, YOLO26, YOLO11, YOLOv9 (c/e), YOLOv8, EoMT, SAM 3, Detectron2 |
| **Semantic Segmentation** | Give every pixel a class | YOLO26, EoMT |
| **Classification** | Categorize images into predefined classes | YOLO26, YOLO11, YOLOv8 |
| **Pose Estimation** | Detect keypoints on people or objects | YOLO26, YOLO11, YOLOv8, RF-DETR (preview) |
| **OBB** | Detect rotated objects with higher precision | YOLO26, YOLO11, YOLOv8 |
| **Open-Vocab Seg** | Segment objects by text concept (no predefined classes) | SAM 3 |

!!! note "What YOLOmatic configures"
    This table lists what each architecture supports upstream. YOLOmatic's model
    menu offers **detection, instance segmentation, semantic segmentation
    (`yolo26-sem`, `eomt-sem`), pose estimation and SAM 3 text-prompted segmentation**.
    Classification and OBB checkpoints are not configured or trained by YOLOmatic.

---

## Architecture Evolution

```
YOLOv8 (2023)

YOLOv9 (Feature optimization)

YOLOv10 (NMS-free inference)

YOLO11 (Efficiency focus) ← Recommended for production

YOLO12 (Attention-centric) ← Research/benchmarking

YOLO26 (Edge optimization) ← Latest / Recommended for edge
```

Parallel families:
- **RF-DETR** — transformer-based, highest mAP
- **EoMT** — DINOv3-based instance and semantic segmentation
- **SAM 3** — open-vocabulary segmentation
- **Detectron2** — Faster R-CNN / Mask R-CNN baselines

---

## Performance Comparison Summary

| Metric | RF-DETR | YOLO26 | YOLO12 | YOLO11 | YOLOv10 | YOLOv9 |
|---|---|---|---|---|---|---|
| mAP (best variant) | 60.1 | 57.5 | 55.2 | 54.7 | 54.4 | 55.6 |
| CPU ms (smallest variant) | — | 5.5 | 10.8 | 8.7 | 9.1 | — |
| Params (smallest) | 7.4M | 2.4M | 2.6M | 2.6M | — | 2.0M |
| Edge Optimized | No | Yes | No | Yes | Yes | Yes |
| Production Ready | Yes | Yes | No | Yes | Yes | Yes |

---

## Roboflow Upload Notes

- YOLOmatic exposes a dedicated `yolomatic-upload` CLI for Roboflow uploads.
- Upload a **full checkpoint** such as `best.pt` or `last.pt`, not generated artifacts like `state_dict.pt`.
- RF-DETR `.pth` checkpoints deploy through RF-DETR's `deploy_to_roboflow(...)` flow and require a workspace, project ID, and project version.
- YOLO26 uploads require a **size-specific** Roboflow model type such as `yolo26n`, `yolo26s`, `yolo26m`, `yolo26l`, or `yolo26x`.
- Workspace defaults can be supplied with `.env` using `ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE`, and `ROBOFLOW_PROJECT_IDS`.
- YOLO-NAS is deprecated in this build because SuperGradients conflicts with RF-DETR training dependencies.

---

## References

- [YOLO26 Documentation](https://docs.ultralytics.com/models/yolo26/)
- [YOLO12 Documentation](https://docs.ultralytics.com/models/yolo12/)
- [YOLO11 Documentation](https://docs.ultralytics.com/models/yolo11/)
- [YOLOv10 Documentation](https://docs.ultralytics.com/models/yolov10/)
- [YOLOv9 Documentation](https://docs.ultralytics.com/models/yolov9/)
- [YOLOv8 Documentation](https://docs.ultralytics.com/models/yolov8/)
- [Ultralytics Model Hub](https://docs.ultralytics.com/models/)
- [RF-DETR GitHub](https://github.com/roboflow/rf-detr)
- [EoMT on GitHub](https://github.com/tue-mps/eomt)
- [SAM 3 on HuggingFace](https://huggingface.co/facebook/sam3)
- [Detectron2 Model Zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md)
