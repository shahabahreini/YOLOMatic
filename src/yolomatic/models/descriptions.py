"""Long-form model family descriptions shown in the Configure Model menu."""
from __future__ import annotations

MODEL_DESCRIPTIONS: dict[str, str] = {
    "yolo26-sem": (
            "[bold cyan]YOLO26 Semantic[/bold cyan]  [green]● Per-pixel segmentation — 2026[/green]\n\n"
            "Dense [bold]per-pixel[/bold] class prediction — no boxes, no instances. "
            "Pick this over [bold]-seg[/bold] when you want one mask for the whole "
            "class (canopy cover, land cover) rather than separately counted objects.\n\n"
            "Trains on ordinary YOLO polygon labels: they are rasterized into masks "
            "on the fly, so an existing [bold]-seg[/bold] dataset works unchanged. "
            "Loss is BCE/CE + Dice; the metric is [bold]mIoU[/bold], not mAP.\n\n"
            "Note the head predicts at stride 8 and upsamples 8x, so fine boundaries "
            "benefit from a larger [bold]imgsz[/bold] more than from a larger model. "
            "Weights: [dim]yolo26<n/s/m/l/x>-sem.pt[/dim], pretrained on Cityscapes "
            "(78.3 to 83.6 mIoU)."
        ),
        "yolo26-pose": (
            "[bold cyan]YOLO26 Pose[/bold cyan]  [green]● Keypoint detection — 2026[/green]\n\n"
            "Latest-generation pose estimation. Trains on YOLO keypoint datasets "
            "(data.yaml with [bold]kpt_shape[/bold] + per-object keypoints). "
            "COCO pose mAP: 56.9 (nano) to 71.7 (xlarge). "
            "Weights: [dim]yolo26<n/s/m/l/x>-pose.pt[/dim]."
        ),
        "yolov11-pose": (
            "[bold cyan]YOLO11 Pose[/bold cyan]  [green]● Keypoint detection[/green]\n\n"
            "Mature, well-supported pose family with official COCO-Pose weights "
            "across n/s/m/l/x. Solid default for custom keypoint datasets."
        ),
        "yolov8-pose": (
            "[bold cyan]YOLOv8 Pose[/bold cyan]  [green]● Keypoint detection[/green]\n\n"
            "Stable, widely-deployed pose family. Choose when you want maximum "
            "ecosystem/tooling compatibility for keypoint models."
        ),
        "detectron2": (
            "[bold cyan]Detectron2[/bold cyan]  [green]● Optional native COCO detection[/green]\n\n"
            "Faster R-CNN and RetinaNet variants using Detectron2's model zoo. "
            "Detectron2 is imported only when you train or predict with this family."
        ),
        "sam3": (
            "[bold cyan]SAM 3[/bold cyan]  [green]● Foundation segmentation — 2025[/green]\n\n"
            "Meta's Segment Anything Model 3. YOLOmatic fine-tunes its mask decoder "
            "here, and runs it from [bold]SAM Segment[/bold] in three ways: segment "
            "everything, by text concept ('vegetation', 'person'), or from YOLO boxes.\n\n"
            "[bold]Parameters[/bold]  848M\n"
            "[bold]Input Size[/bold]  1008×1008\n"
            "[bold]HuggingFace[/bold]  facebook/sam3\n\n"
            "[dim]Gated model — requires a HuggingFace account and Meta's approval. "
            "SAM 3.1 is not offered: its weights are published only for Meta's own code.[/dim]"
        ),
        "eomt-seg": (
            "[bold cyan]EoMT-L Instance[/bold cyan]  [green]● DINOv3 ViT-L segmentation[/green]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • Encoder-only Mask Transformer (CVPR 2025) on a DINOv3 ViT-L/16\n"
            "  • 200 object queries, no separate decoder, no NMS\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, mask mAP)[/dim]\n"
            "  • 45.9 at 640px  →  49.9 at 1280px\n"
            "  • Params: 315M\n\n"
            "[bold]Training[/bold]\n"
            "  Needs polygon or COCO mask labels. By default only the last 4 blocks "
            "and the heads train, which peaked at about 11 GB on a Mac at 640px. "
            "1280px needs far more.\n\n"
            "[dim]Install the 'eomt' extra. Weights are published as MIT but derive "
            "from Meta's DINOv3, so the DINOv3 License applies too.[/dim]"
        ),
        "eomt-sem": (
            "[bold cyan]EoMT-L Semantic[/bold cyan]  [green]● DINOv3 ViT-L per-pixel classes[/green]\n\n"
            "The semantic version of EoMT: one mask per class, no separate objects.\n\n"
            "[bold]Benchmark[/bold]  59.5 mIoU on ADE20K at 512px, 315M params\n\n"
            "[bold]Training[/bold]\n"
            "  Accepts polygon labels, COCO masks, or dense mask PNGs. Reports mIoU.\n\n"
            "[dim]Install the 'eomt' extra. Weights are published as MIT but derive "
            "from Meta's DINOv3, so the DINOv3 License applies too.[/dim]"
        ),
        "detectron2-seg": (
            "[bold cyan]Detectron2 Segmentation[/bold cyan]  [green]● Optional native COCO masks[/green]\n\n"
            "Mask R-CNN instance segmentation with COCO annotations. YOLO polygon "
            "datasets are converted into cached COCO manifests when needed."
        ),
        "rfdetr": (
            "[bold cyan]RF-DETR[/bold cyan]  [green]● Transformer detection[/green]\n\n"
            "Real-time DETR-style object detection with automatic pretrained "
            "weight download. Nano to Large are Apache-2.0. Atto, Femto, Pico, XL "
            "and 2XL need the 'rfdetr[plus]' package and use the PML-1.0 licence."
        ),
        "rfdetr-seg": (
            "[bold cyan]RF-DETR-Seg[/bold cyan]  [green]● Transformer segmentation[/green]\n\n"
            "Instance segmentation variants using RF-DETR's segmentation model "
            "classes. Pretrained weights are downloaded automatically on first use."
        ),
        "rfdetr-pose": (
            "[bold cyan]RF-DETR-Keypoint[/bold cyan]  [yellow]● Transformer pose (preview)[/yellow]\n\n"
            "[bold yellow]Preview architecture[/bold yellow] (RFDETRKeypointPreview), "
            "pretrained on COCO person keypoints. Training requires [bold]COCO "
            "keypoint JSON[/bold]; YOLO pose datasets are auto-converted to cached "
            "COCO manifests. Pretrained weights download automatically on first use."
        ),
        "yolo26": (
            "[bold cyan]YOLO26[/bold cyan]  [green]● Latest — 2026[/green]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • End-to-end NMS-free inference (no post-processing step)\n"
            "  • DFL removed — simpler export, wider edge compatibility\n"
            "  • MuSGD optimizer (hybrid SGD + Muon, inspired by LLM training)\n"
            "  • ProgLoss + STAL loss for better small-object accuracy\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, detection)[/dim]\n"
            "  • mAP:    40.9 (nano)  →  57.5 (xlarge)\n"
            "  • Params: 2.4M (nano)  →  55.7M (xlarge)\n"
            "  • Speed:  5.5 ms CPU  |  0.45 ms GPU (nano)\n\n"
            "[bold]Best for[/bold]\n"
            "  Edge devices, IoT, robotics, CPU-only and mobile deployments"
        ),
        "yolo26-seg": (
            "[bold cyan]YOLO26-Seg[/bold cyan]  [green]● Latest — 2026[/green]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • Same NMS-free, DFL-removed, MuSGD base as YOLO26\n"
            "  • Instance segmentation head for pixel-level boundary detection\n"
            "  • Edge-optimized — fast CPU ONNX inference among seg models\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, segmentation)[/dim]\n"
            "  • mAP box:  40.6 (nano)  →  57.2 (xlarge)\n"
            "  • mAP mask: 34.3 (nano)  →  47.3 (xlarge)\n"
            "  • Params:  2.7M (nano)  →  62.8M (xlarge)\n"
            "  • Speed:   8.9 ms CPU  |  0.51 ms GPU (nano)\n\n"
            "[bold]Best for[/bold]\n"
            "  Pixel-level detection on resource-constrained or edge hardware"
        ),
        "yolov12": (
            "[bold cyan]YOLOv12[/bold cyan]  [yellow]● Research — 2025[/yellow]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • Area Attention mechanism — large receptive field, attention-based\n"
            "  • R-ELAN (Residual Efficient Layer Aggregation Networks)\n"
            "  • Optional FlashAttention for memory-efficient training\n"
            "  • Higher peak accuracy than YOLO11 at cost of stability\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, detection)[/dim]\n"
            "  • mAP:    40.6 (nano)  →  55.2 (xlarge)\n"
            "  • Params: 2.6M (nano)  →  59.1M (xlarge)\n"
            "  • Speed:  10.8 ms CPU  |  0.81 ms GPU (nano)\n\n"
            "[bold]Recommendation[/bold]\n"
            "  [bold red]Not recommended for production[/bold red] — training instability and "
            "high GPU memory consumption. Use YOLO11 or YOLO26 for production."
        ),
        "yolov11": (
            "[bold cyan]YOLOv11[/bold cyan]  [green]● Stable — 2024[/green]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • Improved backbone and neck over YOLOv8\n"
            "  • 22% fewer parameters than YOLOv8m with higher mAP\n"
            "  • Supports all tasks: Detect, Segment, Classify, Pose, OBB\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, detection)[/dim]\n"
            "  • mAP:    39.5 (nano)  →  54.7 (xlarge)\n"
            "  • Params: 2.6M (nano)  →  56.9M (xlarge)\n"
            "  • Speed:  8.7 ms CPU  |  0.40 ms GPU (nano)\n\n"
            "[bold]Best for[/bold]\n"
            "  Production, enterprise, mission-critical applications"
        ),
        "yolov11-seg": (
            "[bold cyan]YOLOv11-Seg[/bold cyan]  [green]● Stable — 2024[/green]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • YOLO11 backbone with segmentation head\n"
            "  • Proven training stability across diverse datasets\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, segmentation)[/dim]\n"
            "  • mAP box:  38.9 (nano)  →  54.7 (xlarge)\n"
            "  • mAP mask: 32.0 (nano)  →  43.8 (xlarge)\n"
            "  • Params:   2.9M (nano)  →  62.1M (xlarge)\n"
            "  • Speed:    12.2 ms CPU  |  0.44 ms GPU (nano)\n\n"
            "[bold]Best for[/bold]\n"
            "  Production segmentation requiring reliability and full benchmark data"
        ),
        "yolov10": (
            "[bold cyan]YOLOv10[/bold cyan]  [dim]● Mature[/dim]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • Anchor-free, NMS-free inference (pre-YOLO26 pioneer)\n"
            "  • 6 size variants: N / S / M / B / L / X\n"
            "  • Dual-head design: one for training, one for inference\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, detection)[/dim]\n"
            "  • mAP:     38.5 (N)  →  54.4 (X)\n"
            "  • Latency: 0.43 ms (N)  →  1.71 ms (X) GPU\n\n"
            "[bold]Recommendation[/bold]\n"
            "  Prefer YOLO11 or YOLO26 for new projects. Use when an existing "
            "pipeline is already built on YOLOv10."
        ),
        "yolov9": (
            "[bold cyan]YOLOv9[/bold cyan]  [dim]● Mature[/dim]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • Programmable Gradient Information (PGI) — preserves full\n"
            "    information through deep network layers\n"
            "  • Generalised Efficient Layer Aggregation Network (GELAN)\n"
            "  • 5 variants: t / s / m / c / e\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, detection)[/dim]\n"
            "  • mAP:    38.3 (tiny)  →  55.6 (extra-large)\n"
            "  • Params: 2.0M (tiny)  →  58.1M (extra-large)\n\n"
            "[bold]Best for[/bold]\n"
            "  When PGI gradient stability is required or a YOLOv9 checkpoint "
            "is already available"
        ),
        "yolov9-seg": (
            "[bold cyan]YOLOv9-Seg[/bold cyan]  [dim]● Mature[/dim]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • PGI-based backbone with segmentation head\n"
            "  • Same GELAN feature aggregation as YOLOv9 detection\n"
            "  • 2 variants with published weights: c / e\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017)[/dim]\n"
            "  • mAP mask: 42.2 (c)  →  44.3 (e)\n\n"
            "[bold]Best for[/bold]\n"
            "  Segmentation when PGI gradient properties are desired "
            "or an existing YOLOv9-seg checkpoint is in use"
        ),
        "yolov8": (
            "[bold cyan]YOLOv8[/bold cyan]  [dim]● Mature — 2023[/dim]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • Anchor-free, decoupled detection head\n"
            "  • Industry-standard baseline — extensively documented\n"
            "  • Broadest third-party tool and framework support\n"
            "  • 5 variants: n / s / m / l / x\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, detection)[/dim]\n"
            "  • mAP:    37.3 (nano)  →  53.9 (xlarge)\n"
            "  • Params: 3.2M (nano)  →  68.2M (xlarge)\n"
            "  • Speed:  9.5 ms CPU  |  0.33 ms GPU (nano)\n\n"
            "[bold]Best for[/bold]\n"
            "  Legacy compatibility, existing YOLOv8 pipelines, or when "
            "maximum ecosystem support is required"
        ),
        "yolov8-seg": (
            "[bold cyan]YOLOv8-Seg[/bold cyan]  [dim]● Mature — 2023[/dim]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • YOLOv8 backbone with segmentation head\n"
            "  • Most widely supported segmentation baseline\n"
            "  • 5 variants: n / s / m / l / x\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, segmentation)[/dim]\n"
            "  • mAP box:  36.7 (nano)  →  53.4 (xlarge)\n"
            "  • mAP mask: 30.5 (nano)  →  43.4 (xlarge)\n"
            "  • Params:   3.4M (nano)  →  71.8M (xlarge)\n"
            "  • Speed:    12.6 ms CPU  |  0.36 ms GPU (nano)\n\n"
            "[bold]Best for[/bold]\n"
            "  Production segmentation requiring maximum ecosystem compatibility"
        ),
        "yolox": (
            "[bold cyan]YOLOX[/bold cyan]  [dim]● Mature[/dim]\n\n"
            "[bold]Architecture[/bold]\n"
            "  • Anchor-free with decoupled classification/regression head\n"
            "  • Simpler training setup than anchor-based predecessors\n"
            "  • 4 variants: S / M / L / X\n\n"
            "[bold]Benchmarks[/bold]  [dim](COCO val2017, detection)[/dim]\n"
            "  • mAP:    40.5 (S)  →  51.1 (X)\n"
            "  • Params: 9.0M (S)  →  99.1M (X)\n"
            "  • Speed:  9.8 ms (S)  →  17.3 ms (X)  [dim](V100 GPU)[/dim]\n\n"
            "[bold]Best for[/bold]\n"
            "  When a clean anchor-free baseline and training stability "
            "are the primary requirements"
        ),
}
