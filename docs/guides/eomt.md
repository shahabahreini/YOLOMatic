---
title: "EoMT with DINOv3: instance and semantic segmentation"
description: "Fine-tune EoMT on a DINOv3 ViT-L backbone with YOLOmatic: install, dataset rules, training settings, memory use, prediction and licence."
---

# EoMT (DINOv3 ViT-L)

[EoMT](https://github.com/tue-mps/eomt) is a segmentation model that uses a plain
Vision Transformer with no separate decoder. YOLOmatic fine-tunes the published
versions built on Meta's DINOv3 ViT-L backbone, through Hugging Face Transformers.

Choose it when mask quality matters more than speed. For edge devices or fast
training, use [YOLO26](models.md#yolo26) instead.

## Models

| Model in YOLOmatic | Task | Input size | Published score | Starting weights |
|---|---|---:|---|---|
| `EoMT-L-640-seg` | Instance | 640 | 45.9 mask mAP (COCO) | `tue-mps/eomt-dinov3-coco-instance-large-640` |
| `EoMT-L-1280-seg` | Instance | 1280 | 49.9 mask mAP (COCO) | `tue-mps/eomt-dinov3-coco-instance-large-1280` |
| `EoMT-L-512-sem` | Semantic | 512 | 59.5 mIoU (ADE20K) | `tue-mps/eomt-dinov3-ade-semantic-large-512` |

Each has 315 million parameters. The weights are a 1.26 GB download on first use
and need no Hugging Face account.

- **Instance** gives every object its own mask, and is scored with mask mAP.
- **Semantic** gives every pixel a class without separating objects, and is scored with mIoU.

## Install

EoMT uses Transformers and Accelerate, which the `eomt` extra installs:

```sh
uv tool install --python 3.12 "yolomatic[eomt] @ git+https://github.com/shahabahreini/YOLOMatic@v7.1.0"
uv sync --extra eomt     # in a repository checkout
```

EoMT needs YOLOmatic 7.1.0 or later.

## Dataset

EoMT needs masks. Bounding boxes alone are not enough, and training stops with an
error if no masks are found.

| Labels | Instance | Semantic |
|---|---|---|
| YOLO polygons | Yes, converted to COCO for you | Yes |
| COCO JSON with polygons or RLE masks | Yes | Yes |
| Mask PNGs (`task: semantic` and `masks_dir` in `data.yaml`) | No | Yes, used as they are |
| Boxes only | No | No |

For semantic training, pixels outside every polygon become a `background` class.
Mask PNGs hold one class number per pixel, and the value 255 is ignored.
[Augment Dataset](augmentation.md) can write such masks.

Images without objects are kept. The best model is chosen on the validation split.
Without that split, the last epoch is saved and no score is reported.

## Train

1. Run `uv run yolomatic` and select **Configure Model**.
2. Pick `eomt-seg` or `eomt-sem`, then a model and your dataset.
3. Save the config, then train:

```sh
uv run yolomatic train --config configs/my_eomt_run.yaml
```

### Main settings

| Setting | Default | Meaning |
|---|---|---|
| `strategy` | `last_blocks` | Trains the last 4 of 24 blocks and the output heads. `full` trains everything and needs far more memory. |
| `batch_size` | `1` | Images held in memory at once. |
| `grad_accum_steps` | `4` | Batches added up before each weight update. |
| `input_size` | From the model | Must be a multiple of 16. |
| `learning_rate` | `0.0001` | Rate for the last blocks and heads. |
| `backbone_lr_mult` | `0.1` | Multiplies the rate for the earlier blocks. Only used by `full`. |
| `scale_min`, `scale_max` | `0.5`, `1.5` | Range of random resizing. |

### Memory

Measured on an Apple Silicon Mac with batch size 1 and `last_blocks`. This is the
peak for the whole process:

| Model | Peak memory |
|---|---:|
| `EoMT-L-640-seg` | about 10.6 GB |
| `EoMT-L-512-sem` | about 8.5 GB |

Training with the 1280 model, the `full` strategy and NVIDIA GPUs has not been
measured. If memory runs out, lower `input_size` or stay with `last_blocks`.

EoMT trains on one device. To choose a GPU, set `CUDA_VISIBLE_DEVICES` and keep
`device: cuda`.

## Results

Each run is saved in `runs/eomt/<date>/`:

- `best/`: the best model, ready for prediction and further training. Plain
  Transformers code can load this folder too.
- `checkpoint-*/`: the latest and best training states, which can be deleted after
  the run. If training is interrupted, these folders can be used for prediction.
- TensorBoard logs, shown by `uv run yolomatic tensorboard`.

To continue on new data, use **Configure Fine-Tune** and pick the run's `best` folder.

## Predict

```sh
uv run yolomatic predict --weight runs/eomt/<date>/best --source images/
```

Results go to `runs/predict/eomt/<date>/`:

| Task | Files per image |
|---|---|
| Instance | `<name>.jpg` with the masks drawn on it, and `<name>.json` with class, score, box and polygons |
| Semantic | `<name>.jpg` with the classes tinted, and `<name>_classes.png` with one class number per pixel |

`--conf` sets the lowest instance score to keep, and has no effect on semantic
models. After a very short training run scores are low, so try `--conf 0.1`.

## Not supported

- Export to ONNX or TensorRT
- Roboflow upload
- The YOLOmatic benchmark
- Training on several GPUs at once

## Licence

The EoMT weights are published as MIT. They are derived from DINOv3, so read
[Meta's DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/)
before you share or sell anything built on them.

Related pages: [Datasets](datasets.md), [Models](models.md), [CLI commands](../reference/cli-commands.md).
