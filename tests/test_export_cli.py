from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

from yolomatic.utils.export_config import (
    ExportModelDetails,
    build_export_kwargs,
    extract_model_details,
    filter_export_defaults,
    filter_export_definitions,
    to_ultralytics_export_args,
)


@dataclass(frozen=True)
class Param:
    name: str
    default: Any
    value_type: str


PARAMS = [
    Param("half", False, "bool"),
    Param("workspace", 4.0, "float"),
    Param("dynamic", False, "bool"),
    Param("batch", 1, "int"),
    Param("opset", 17, "int"),
    Param("data", "", "str"),
    Param("trt_dynamic_batch", True, "bool"),
]


class ExportCliTests(unittest.TestCase):
    def test_load_model_details_reads_task_and_classes_from_loaded_model(self) -> None:
        class Model:
            task = "segment"
            names = {1: "tree", 0: "weed"}
            model_name = "yolo11s-seg"

        details = extract_model_details("best.pt", Model())

        self.assertEqual(details.task, "segment")
        self.assertEqual(details.class_count, 2)
        self.assertEqual(details.class_names, ("weed", "tree"))
        self.assertEqual(details.model_name, "yolo11s-seg")

    def test_tensorrt_workspace_is_preserved_for_all_gpu_sizes(self) -> None:
        kwargs = build_export_kwargs(
            "engine",
            PARAMS,
            {"workspace", "dynamic", "batch", "opset"},
            {"workspace": 18.0, "dynamic": True, "batch": 4, "opset": 12},
        )

        self.assertEqual(kwargs["workspace"], 18.0)

    def test_tensorrt_dynamic_batch_defaults_to_max_batch_when_batch_is_one(self) -> None:
        kwargs = build_export_kwargs(
            "engine",
            PARAMS,
            {"dynamic", "batch", "opset"},
            {"dynamic": True, "batch": 1, "opset": 12},
        )

        self.assertEqual(kwargs["batch"], 16)

    def test_tensorrt_opset_is_preserved_for_non_segmentation_exports(self) -> None:
        kwargs = build_export_kwargs(
            "engine",
            PARAMS,
            {"half", "dynamic", "opset"},
            {"half": True, "dynamic": True, "opset": 17},
            model_details=ExportModelDetails(path="best.pt", task="detect"),
        )

        self.assertEqual(kwargs["opset"], 17)

    def test_tensorrt_opset_is_limited_for_dynamic_fp16_segmentation(self) -> None:
        warnings: list[str] = []

        kwargs = build_export_kwargs(
            "engine",
            PARAMS,
            {"half", "dynamic", "opset"},
            {"half": True, "dynamic": True, "opset": 17},
            warn=warnings.append,
            model_details=ExportModelDetails(path="best.pt", task="segment"),
        )

        self.assertEqual(kwargs["opset"], 12)
        self.assertTrue(any("dynamic FP16 segmentation" in warning for warning in warnings))

    def test_empty_optional_string_values_are_omitted(self) -> None:
        kwargs = build_export_kwargs(
            "onnx",
            PARAMS,
            {"format", "data"},
            {"data": ""},
        )

        self.assertNotIn("data", kwargs)

    def test_engine_options_keep_workspace_and_hide_keras_optimize(self) -> None:
        filtered = filter_export_definitions(
            PARAMS + [Param("keras", False, "bool"), Param("optimize", False, "bool")],
            "engine",
            ExportModelDetails(path="best.pt", task="detect"),
        )

        names = {param.name for param in filtered}
        self.assertIn("workspace", names)
        self.assertNotIn("keras", names)
        self.assertNotIn("optimize", names)

    def test_classification_model_hides_nms(self) -> None:
        filtered = filter_export_definitions(
            PARAMS + [Param("nms", False, "bool")],
            "onnx",
            ExportModelDetails(path="best.pt", task="classify"),
        )

        self.assertNotIn("nms", {param.name for param in filtered})

    def test_format_defaults_are_filtered_to_applicable_options(self) -> None:
        defaults = filter_export_defaults(
            {
                "half": False,
                "workspace": 4.0,
                "keras": False,
                "optimize": False,
                "opset": 17,
            },
            "torchscript",
            ExportModelDetails(path="best.pt", task="detect"),
        )

        self.assertEqual(defaults, {"half": False})

    def _validate(self, args: dict[str, Any]) -> None:
        from ultralytics.cfg import get_cfg
        from ultralytics.engine.exporter import export_formats, validate_args

        table = export_formats()
        supported = dict(zip(table["Argument"], table["Arguments"]))
        validate_args(args["format"], get_cfg(overrides={"batch": 1, **args}), supported[args["format"]])

    def test_ultralytics_accepts_every_option_the_menu_offers(self) -> None:
        from yolomatic.cli.export import SUPPORTED_FORMATS
        from yolomatic.utils.export_config import applicable_export_param_names

        on = {"half": True, "int8": True, "dynamic": True, "simplify": True, "nms": True,
              "workspace": 4.0, "batch": 2, "opset": 17, "data": "coco8.yaml"}
        for fmt in SUPPORTED_FORMATS.values():
            for name in applicable_export_param_names(fmt) & set(on):
                with self.subTest(format=fmt, option=name):
                    warnings: list[str] = []
                    args = to_ultralytics_export_args({"format": fmt, name: on[name]}, warn=warnings.append)
                    self._validate(args)
                    self.assertEqual(warnings, [])

    def test_export_settings_saved_by_older_versions_still_work(self) -> None:
        old = {"format": "onnx", "optimize": True, "half": False, "nms": True, "int8": False,
               "dynamic": False, "simplify": True, "opset": None, "keras": False}
        warnings: list[str] = []
        args = to_ultralytics_export_args(old, warn=warnings.append)
        self._validate(args)
        self.assertNotIn("optimize", args)
        self.assertTrue(args["simplify"])
        self.assertIn("optimize", warnings[0])
        for old_name in ("tflite", "tfjs"):
            args = to_ultralytics_export_args({**old, "format": old_name, "int8": True})
            self.assertEqual((args["format"], args["quantize"]), ("litert", 8))
            self._validate(args)

    def test_tensorrt_dynamic_batch_option_is_preserved(self) -> None:
        kwargs = build_export_kwargs(
            "engine",
            PARAMS,
            {"dynamic", "trt_dynamic_batch", "batch"},
            {"dynamic": True, "trt_dynamic_batch": True, "batch": 8},
        )

        self.assertTrue(kwargs.get("trt_dynamic_batch"))
        self.assertEqual(kwargs.get("batch"), 8)

    def test_tensorrt_dynamic_batch_keeps_batch_one_when_specified(self) -> None:
        kwargs = build_export_kwargs(
            "engine",
            PARAMS,
            {"dynamic", "trt_dynamic_batch", "batch"},
            {"dynamic": True, "trt_dynamic_batch": True, "batch": 1},
        )

        self.assertTrue(kwargs.get("trt_dynamic_batch"))
        self.assertEqual(kwargs.get("batch"), 1)

    @patch("builtins.input", return_value="")
    @patch("yolomatic.cli.export.shutil.move")
    @patch("yolomatic.cli.export.load_model_details")
    @patch("yolomatic.cli.export.get_user_choice")
    @patch("yolomatic.cli.export.get_user_multi_select")
    @patch("yolomatic.cli.export.import_ultralytics_yolo")
    def test_export_relocation_calls_shutil_move(
        self, mock_yolo_import, mock_select, mock_choice, mock_details, mock_move, mock_input
    ) -> None:
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock

        from yolomatic.cli.export import ExportModelDetails, main

        with tempfile.TemporaryDirectory() as tmp:
            fake_weight = Path(tmp) / "best.pt"
            fake_weight.touch()
            fake_exported = Path(tmp) / "best.onnx"
            fake_exported.touch()

            mock_details.return_value = ExportModelDetails(path=str(fake_weight), task="detect")
            mock_choice.return_value = "ONNX"
            mock_select.return_value = (set(), {})

            with patch("ultralytics.YOLO") as mock_yolo_cls:
                mock_model = MagicMock()
                mock_model.export.return_value = str(fake_exported)
                mock_yolo_cls.return_value = mock_model

                main(["--weight", str(fake_weight)])

            mock_move.assert_called_once()
            self.assertEqual(mock_move.call_args[0][0], fake_exported)


if __name__ == "__main__":
    unittest.main()
