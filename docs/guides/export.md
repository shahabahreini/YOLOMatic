---
title: "Export YOLO to ONNX, TensorRT, CoreML, OpenVINO"
description: "Export YOLOmatic trained models to ONNX, TensorRT, CoreML, LiteRT (TFLite), OpenVINO, and other deployment formats."
---

# Export & Deployment

After training a model with YOLOmatic, you can export it to a deployment-ready format suited for your target hardware. YOLOmatic supports all export formats provided by the Ultralytics framework for YOLO-family models.

---

## Supported Export Formats

These are the formats in YOLOmatic's export menu, checked against Ultralytics 8.4.265:

| Format | Flag | Target | FP16 | INT8 |
|---|---|---|---|---|
| **ONNX** | `onnx` | Most runtimes; the portable default | Yes | Yes |
| **TensorRT** | `engine` | NVIDIA GPUs on Linux and Windows | Yes | Yes |
| **OpenVINO** | `openvino` | Intel CPU, GPU and NPU | Yes | Yes |
| **CoreML** | `coreml` | macOS and iOS (`.mlpackage`) | Yes | Yes |
| **LiteRT** (formerly TensorFlow Lite) | `litert` | Android and embedded (`.tflite`) | No | Yes |
| **TensorFlow SavedModel** | `saved_model` | TensorFlow Serving | No | No |
| **Edge TPU** | `edgetpu` | Google Coral | No | Always |
| **NCNN** | `ncnn` | ARM and mobile CPU | Yes | No |
| **MNN** | `mnn` | Mobile and embedded | Yes | Yes |
| **PaddlePaddle** | `paddle` | Baidu's inference stack | No | No |
| **RKNN** | `rknn` | Rockchip NPU boards | Yes | Yes |
| **TorchScript** | `torchscript` | PyTorch without Python | Yes | No |

Ultralytics also exports to vendor-specific targets such as Hailo, Qualcomm and
ExecuTorch. See its [export page](https://docs.ultralytics.com/modes/export/).

!!! note "Renamed in Ultralytics 8.4.83"
    `litert` replaced `tflite` and `tfjs`. Saved configs that use the old names still
    work: YOLOmatic exports LiteRT instead.

RF-DETR runs are exported to ONNX at the end of training. EoMT, SAM 3 and Detectron2
models have no export step in YOLOmatic.

---

## Exporting via the TUI

The training config has an `export` block. YOLOmatic exports the best checkpoint in that format when training ends.

For standalone export after training, run:

```sh
uv run yolomatic-export
```

The export wizard loads the selected `.pt` checkpoint first, shows its detected
task and class metadata, then hides export options that are not applicable to
that model and target format. For example, TensorRT-only workspace settings are
shown only for `engine` exports, and NMS options are hidden for classification
models.

---

## Exporting via Python

After training, export using the Ultralytics `YOLO` class:

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

# ONNX — universal, most compatible
model.export(format="onnx")

# TensorRT — fastest on NVIDIA GPU
model.export(format="engine")

# CoreML — Apple devices
model.export(format="coreml")

# LiteRT (TensorFlow Lite) — Android / embedded
model.export(format="litert")

# OpenVINO — Intel hardware
model.export(format="openvino")

# NCNN — ARM / mobile CPU
model.export(format="ncnn")
```

The exported file is saved in the same directory as the source `.pt` weight.

---

## Advanced Export Options

### Half Precision (FP16)

Reduces model size and improves throughput on supported hardware at a small accuracy cost:

```python
model.export(format="engine", quantize=16)   # TensorRT FP16
model.export(format="onnx", quantize=16)     # ONNX FP16
```

### INT8 Quantization

Further reduces size and latency for edge deployment:

```python
model.export(format="litert", quantize=8, data="data.yaml")   # LiteRT INT8
model.export(format="engine", quantize=8, data="data.yaml")   # TensorRT INT8
```

INT8 export needs sample images (`data`) to keep its accuracy. `quantize` replaced the
older `half=True` and `int8=True`. YOLOmatic's menu and configs keep those two names
and translate them.

### Dynamic Input Shapes

Allows the exported model to accept variable batch sizes or image dimensions at inference time:

```python
model.export(format="onnx", dynamic=True)
```

### TensorRT Dynamic Batch Mode

For TensorRT (`engine`) exports, using fully dynamic shapes (dynamic batch size AND variable image resolutions) can sometimes cause compilation to fail or lead to "tactic-not-found" builder crashes.

To solve this, YOLOmatic introduces the `trt_dynamic_batch` parameter:
* **Behavior:** When `dynamic=True` and `trt_dynamic_batch=True`, the builder locks image dimensions to the selected fixed resolution (e.g. 640x640) while keeping only the batch dimension dynamic.
* **Benefits:** Bypasses common TensorRT builder issues while retaining variable batch-size runtime flexibility.
* **TUI Configuration:** Enabled via the **TRT Dynamic Batch Only** toggle in the export wizard step.
* **Config YAML:**
  ```yaml
  export:
    format: engine
    dynamic: true
    trt_dynamic_batch: true
  ```

### TensorRT Workspace

For TensorRT exports, `workspace` controls how much temporary GPU memory the
TensorRT builder may use while compiling the engine:

```python
model.export(format="engine", workspace=8.0)
```

YOLOmatic preserves the selected workspace value instead of clamping it to a
specific GPU profile. Tune it for the GPU that builds the engine: larger values
can let TensorRT search more tactics, while smaller values reduce build-time
memory pressure.

### Include NMS in Export

For formats where post-processing is handled externally, you can embed NMS into the export:

```python
model.export(format="onnx", nms=True)
```

---

## Platform / Hardware Target Mapping

| Deployment Target | Recommended Format | Notes |
|---|---|---|
| NVIDIA GPU server | `engine` (TensorRT) | Best throughput; build on the same CUDA version as the target server |
| NVIDIA Jetson | `engine` (TensorRT) | Use Jetson's local TensorRT; do not cross-compile |
| Apple Silicon Mac | `coreml` | `.mlpackage` runs natively on Apple Silicon |
| iPhone / iPad | `coreml` | Submit `.mlpackage` directly to Xcode |
| Android | `litert` | Use the LiteRT runtime |
| Google Coral (Edge TPU) | `edgetpu` | The export needs Google's Edge TPU compiler, which runs on Linux |
| Intel CPU / iGPU / NPU | `openvino` | Use OpenVINO Model Server for serving |
| ARM CPU / Raspberry Pi | `ncnn` | No external runtime needed; ships as `.bin` + `.param` |
| Rockchip board | `rknn` | Use RKNN Toolkit post-export |
| Cloud API (any framework) | `onnx` | Use ONNX Runtime or Triton Inference Server |

---

## ONNX Export Prerequisites

ONNX export requires `onnx` and `onnxslim` in the environment. They are in the optional `export` extra. From a repository checkout:

```sh
uv sync --extra export
```

TensorRT export additionally requires:
1. A CUDA-capable GPU with matching CUDA/cuDNN installed
2. The `tensorrt` extra (`uv sync --extra tensorrt`)
3. The export must run on the same machine where inference will happen
4. A workspace value that fits the build GPU and model size

---

## Roboflow Deployment

After exporting, you can upload and deploy your checkpoint to Roboflow:

```sh
uv run yolomatic-upload
```

See [Cloud Upload](cloud-upload.md) for the full workflow. Note that for Roboflow you upload the `.pt` checkpoint directly — Roboflow handles conversion server-side.

Related pages: [Cloud Upload](cloud-upload.md), [Models](models.md), [CLI Commands](../reference/cli-commands.md).
