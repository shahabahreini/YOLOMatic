from yolomatic.models.detectron2 import detectron2_table_rows
from yolomatic.models.eomt import eomt_table_rows
from yolomatic.models.rfdetr import rfdetr_table_rows
from yolomatic.models.sam import sam_table_rows

# Copied from the official model pages on 2026-12-29:
# https://docs.ultralytics.com/models/ and /tasks/, and the YOLOX README.
# Ultralytics times are for one image: CPU is ONNX Runtime on 8 AMD EPYC 9655 cores,
# GPU is TensorRT FP16 on an NVIDIA RTX PRO 6000. They are not comparable with the
# older T4/A100 figures, nor with the RF-DETR (T4) and YOLOX (V100) ones.
_DETECTION = ("Input Size", "mAPval 50-95", "CPU (ms)", "GPU (ms)", "params (M)", "FLOPs (B)")
_SEGMENTATION = (
    "Input Size", "mAPval box 50-95", "mAPval mask 50-95", "CPU (ms)", "GPU (ms)", "params (M)", "FLOPs (B)",
)
_POSE = ("Input Size", "mAPpose 50-95", "mAPpose 50", "CPU (ms)", "GPU (ms)", "params (M)", "FLOPs (B)")


def _rows(columns: tuple[str, ...], *models: tuple[object, ...]) -> list[dict[str, object]]:
    return [dict(zip(("Model", *columns), model, strict=True)) for model in models]


model_data_dict = {
    "detectron2": detectron2_table_rows("detection"),
    "detectron2-seg": detectron2_table_rows("segmentation"),
    "sam3": sam_table_rows(),
    "eomt-seg": eomt_table_rows("segmentation"),
    "eomt-sem": eomt_table_rows("semantic"),
    "rfdetr": rfdetr_table_rows("detection"),
    "rfdetr-seg": rfdetr_table_rows("segmentation"),
    "rfdetr-pose": rfdetr_table_rows("pose"),
    "yolo26": _rows(
        ("Input Size", "mAPval 50-95", "mAPval 50-95 (end-to-end)", "CPU (ms)", "GPU (ms)", "params (M)", "FLOPs (B)"),
        ("YOLO26n", 640, 40.9, 40.1, "5.49 ± 0.03", "0.447 ± 0.001", 2.4, 5.5),
        ("YOLO26s", 640, 48.6, 47.8, "15.83 ± 0.06", "0.592 ± 0.001", 9.5, 20.9),
        ("YOLO26m", 640, 53.1, 52.5, "47.82 ± 0.11", "0.924 ± 0.009", 20.4, 68.4),
        ("YOLO26l", 640, 55.0, 54.4, "59.54 ± 0.17", "1.251 ± 0.012", 24.8, 86.8),
        ("YOLO26x", 640, 57.5, 56.9, "125.82 ± 0.19", "1.859 ± 0.022", 55.7, 194.4),
    ),
    "yolo26-seg": _rows(
        _SEGMENTATION,
        ("YOLO26n-seg", 640, 40.6, 34.3, "8.92 ± 0.24", "0.506 ± 0.001", 2.7, 9.3),
        ("YOLO26s-seg", 640, 48.2, 40.4, "26.06 ± 0.16", "0.669 ± 0.001", 10.4, 34.5),
        ("YOLO26m-seg", 640, 53.1, 44.3, "81.33 ± 0.10", "1.170 ± 0.023", 23.6, 121.7),
        ("YOLO26l-seg", 640, 55.2, 45.9, "92.02 ± 0.36", "1.511 ± 0.014", 28.0, 140.1),
        ("YOLO26x-seg", 640, 57.2, 47.3, "197.15 ± 0.39", "2.274 ± 0.030", 62.8, 314.0),
    ),
    # Per-pixel classes, scored on Cityscapes. The FLOPs column is named differently so the
    # batch-size heuristics, which expect figures at the training size, do not read it.
    "yolo26-sem": _rows(
        ("Input Size", "mIoU", "CPU (ms)", "GPU (ms)", "params (M)", "FLOPs (B) at 1024×2048"),
        ("YOLO26n-sem", "1024 × 2048", 78.3, "52.33 ± 0.13", "0.672 ± 0.006", 1.6, 23.8),
        ("YOLO26s-sem", "1024 × 2048", 80.8, "112.10 ± 0.16", "1.041 ± 0.014", 6.5, 91.0),
        ("YOLO26m-sem", "1024 × 2048", 82.0, "267.82 ± 0.61", "1.929 ± 0.020", 14.3, 305.5),
        ("YOLO26l-sem", "1024 × 2048", 82.9, "332.82 ± 0.60", "2.567 ± 0.003", 17.8, 388.2),
        ("YOLO26x-sem", "1024 × 2048", 83.6, "695.97 ± 1.52", "5.004 ± 0.073", 40.1, 866.9),
    ),
    "yolo26-pose": _rows(
        _POSE,
        ("YOLO26n-pose", 640, 56.9, 83.1, "7.16 ± 0.23", "0.448 ± 0.001", 2.9, 7.6),
        ("YOLO26s-pose", 640, 62.9, 86.7, "17.67 ± 0.11", "0.591 ± 0.004", 10.4, 24.1),
        ("YOLO26m-pose", 640, 68.8, 89.6, "48.92 ± 1.66", "0.964 ± 0.007", 21.5, 73.3),
        ("YOLO26l-pose", 640, 70.3, 90.6, "61.87 ± 0.16", "1.298 ± 0.002", 25.9, 91.7),
        ("YOLO26x-pose", 640, 71.7, 91.0, "129.20 ± 0.75", "1.926 ± 0.015", 57.6, 202.3),
    ),
    "yolov12": _rows(
        _DETECTION,
        ("YOLO12n", 640, 40.6, 10.8, 0.809, 2.6, 7.5),
        ("YOLO12s", 640, 48.0, 21.01, 1.172, 9.3, 23.3),
        ("YOLO12m", 640, 52.5, 57.08, 1.57, 20.2, 70.7),
        ("YOLO12l", 640, 53.7, 79.33, 2.655, 26.4, 95.4),
        ("YOLO12x", 640, 55.2, 156.88, 3.378, 59.1, 208.9),
    ),
    "yolov11": _rows(
        _DETECTION,
        ("YOLO11n", 640, 39.5, "8.66 ± 0.33", "0.399 ± 0.001", 2.6, 6.5),
        ("YOLO11s", 640, 47.0, "19.01 ± 0.10", "0.523 ± 0.002", 9.4, 21.6),
        ("YOLO11m", 640, 51.5, "48.47 ± 1.59", "0.898 ± 0.006", 20.1, 68.1),
        ("YOLO11l", 640, 53.4, "60.03 ± 1.83", "1.269 ± 0.009", 25.3, 87.2),
        ("YOLO11x", 640, 54.7, "127.95 ± 1.28", "1.854 ± 0.025", 56.9, 195.3),
    ),
    "yolov11-seg": _rows(
        _SEGMENTATION,
        ("YOLO11n-seg", 640, 38.9, 32.0, "12.16 ± 0.41", "0.435 ± 0.002", 2.9, 9.8),
        ("YOLO11s-seg", 640, 46.6, 37.8, "26.79 ± 0.86", "0.558 ± 0.004", 10.1, 33.1),
        ("YOLO11m-seg", 640, 51.5, 41.5, "79.33 ± 0.15", "1.086 ± 0.002", 22.4, 113.3),
        ("YOLO11l-seg", 640, 53.4, 42.9, "91.00 ± 0.21", "1.471 ± 0.015", 27.6, 132.4),
        ("YOLO11x-seg", 640, 54.7, 43.8, "189.46 ± 0.73", "2.232 ± 0.023", 62.1, 296.7),
    ),
    "yolov11-pose": _rows(
        _POSE,
        ("YOLO11n-pose", 640, 50.0, 81.0, "9.93 ± 0.04", "0.406 ± 0.001", 2.9, 7.5),
        ("YOLO11s-pose", 640, 58.9, 86.3, "20.24 ± 0.09", "0.521 ± 0.003", 9.9, 23.2),
        ("YOLO11m-pose", 640, 64.9, 89.4, "51.82 ± 0.15", "0.944 ± 0.008", 20.9, 71.5),
        ("YOLO11l-pose", 640, 66.1, 89.9, "61.48 ± 2.06", "1.306 ± 0.008", 26.1, 90.6),
        ("YOLO11x-pose", 640, 69.5, 91.1, "133.27 ± 0.64", "1.936 ± 0.015", 58.8, 203.1),
    ),
    "yolov10": _rows(
        ("Input Size", "mAPval 50-95", "FLOPs (G)", "CPU (ms)", "GPU (ms)"),
        ("YOLOv10-N", 640, 38.5, 6.7, 9.08, 0.433),
        ("YOLOv10-S", 640, 46.3, 21.6, 17.32, 0.575),
        ("YOLOv10-M", 640, 51.1, 59.1, 41.81, 0.952),
        ("YOLOv10-B", 640, 52.5, 92.0, 64.4, 1.089),
        ("YOLOv10-L", 640, 53.2, 120.3, 83.23, 1.303),
        ("YOLOv10-X", 640, 54.4, 160.4, 119.55, 1.705),
    ),
    "yolov9": _rows(
        ("Input Size", "mAPval 50-95", "mAPval 50", "params (M)", "FLOPs (B)"),
        ("YOLOv9t", 640, 38.3, 53.1, 2.0, 7.7),
        ("YOLOv9s", 640, 46.8, 63.4, 7.2, 26.7),
        ("YOLOv9m", 640, 51.4, 68.1, 20.1, 76.8),
        ("YOLOv9c", 640, 53.0, 70.2, 25.5, 102.8),
        ("YOLOv9e", 640, 55.6, 72.8, 58.1, 192.5),
    ),
    # Only c and e have published weights. YOLO12 has none for segmentation.
    "yolov9-seg": _rows(
        ("Input Size", "mAPval box 50-95", "mAPval mask 50-95", "params (M)", "FLOPs (B)"),
        ("YOLOv9c-seg", 640, 52.4, 42.2, 27.9, 159.4),
        ("YOLOv9e-seg", 640, 55.1, 44.3, 60.5, 248.4),
    ),
    "yolov8": _rows(
        _DETECTION,
        ("YOLOv8n", 640, 37.3, 9.54, 0.328, 3.2, 8.7),
        ("YOLOv8s", 640, 44.9, 20.86, 0.492, 11.2, 28.6),
        ("YOLOv8m", 640, 50.2, 52.42, 0.836, 25.9, 78.9),
        ("YOLOv8l", 640, 52.9, 101.19, 1.295, 43.7, 165.1),
        ("YOLOv8x", 640, 53.9, 164.01, 1.744, 68.2, 257.8),
    ),
    "yolov8-seg": _rows(
        _SEGMENTATION,
        ("YOLOv8n-seg", 640, 36.7, 30.5, 12.58, 0.359, 3.4, 12.0),
        ("YOLOv8s-seg", 640, 44.6, 36.8, 29.36, 0.579, 11.8, 40.1),
        ("YOLOv8m-seg", 640, 49.9, 40.8, 69.19, 0.984, 27.3, 104.5),
        ("YOLOv8l-seg", 640, 52.3, 42.6, 130.4, 1.557, 46.0, 210.4),
        ("YOLOv8x-seg", 640, 53.4, 43.4, 204.4, 2.048, 71.8, 328.4),
    ),
    "yolov8-pose": _rows(
        _POSE,
        ("YOLOv8n-pose", 640, 50.4, 80.1, 9.93, 0.351, 3.3, 9.2),
        ("YOLOv8s-pose", 640, 60.0, 86.2, 22.7, 0.524, 11.6, 30.2),
        ("YOLOv8m-pose", 640, 65.0, 88.8, 54.72, 0.874, 26.4, 81.0),
        ("YOLOv8l-pose", 640, 67.6, 90.0, 104.33, 1.318, 44.5, 168.5),
        ("YOLOv8x-pose", 640, 69.2, 90.2, 166.15, 1.823, 69.5, 263.2),
    ),
    "yolox": _rows(
        ("Input Size", "mAPval 50-95", "params (M)", "FLOPs (G)", "V100 (ms)"),
        ("YOLOX-S", 640, 40.5, 9.0, 26.8, 9.8),
        ("YOLOX-M", 640, 46.9, 25.3, 73.8, 12.3),
        ("YOLOX-L", 640, 49.7, 54.2, 155.6, 14.5),
        ("YOLOX-X", 640, 51.1, 99.1, 281.9, 17.3),
    ),
}
