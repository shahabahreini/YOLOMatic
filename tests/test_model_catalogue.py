"""The menus offer only loadable models, and SAM and RF-DETR pick the right classes."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from yolomatic.cli import sam_predict
from yolomatic.models.data import model_data_dict
from yolomatic.models.rfdetr import RFDETR_VARIANTS, infer_rfdetr_class
from yolomatic.models.sam import SAM_VARIANTS, check_sam_model_id


class CatalogueTest(unittest.TestCase):
    def test_every_menu_entry_has_a_table_and_a_description(self) -> None:
        from yolomatic.cli.run import get_model_menu
        from yolomatic.models.descriptions import MODEL_DESCRIPTIONS

        families = {item for item in get_model_menu() if not item.startswith("[")}
        self.assertEqual(families, set(model_data_dict))
        self.assertEqual(families, set(MODEL_DESCRIPTIONS))
        for family, rows in model_data_dict.items():
            with self.subTest(family=family):
                self.assertEqual({tuple(row) for row in rows}, {tuple(rows[0])})  # the table uses one header

    def test_segmentation_weights_that_were_never_published_are_not_offered(self) -> None:
        self.assertNotIn("yolov12-seg", model_data_dict)
        self.assertEqual([row["Model"] for row in model_data_dict["yolov9-seg"]], ["YOLOv9c-seg", "YOLOv9e-seg"])


class RFDETRIdentityTest(unittest.TestCase):
    def test_variants_exist_in_the_installed_package(self) -> None:
        import rfdetr

        for variant in RFDETR_VARIANTS.values():
            if variant.plus and importlib.util.find_spec("rfdetr_plus") is None:
                continue
            self.assertTrue(hasattr(rfdetr, variant.class_name), variant.class_name)

    def test_checkpoint_names_its_class_even_when_sizes_share_a_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint_best_total.pth"
            for extra, expected in (
                ({"model_name": "RFDETRFemto"}, "RFDETRFemto"),
                ({"model_name": "RFDETRNano"}, "RFDETRNano"),
                ({}, "RFDETRNano"),  # written before RF-DETR stored names, so never Femto
            ):
                torch.save({"args": {"resolution": 384}, **extra}, path)
                self.assertEqual(infer_rfdetr_class(path), expected)
        self.assertEqual(infer_rfdetr_class("/runs/RF-DETR-Pico-1/best.pth"), "RFDETRPico")


class _Batch(dict):
    __getattr__ = dict.__getitem__

    def to(self, _device: str) -> _Batch:
        return self


class SamTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.image = self.root / "a.png"
        pixels = np.random.default_rng(0).integers(0, 256, (60, 100, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(self.image)

    def test_sam_3_1_is_rejected_with_the_fix(self) -> None:
        for variant in SAM_VARIANTS.values():
            check_sam_model_id(variant.hf_model_id)
        with self.assertRaisesRegex(ValueError, "facebook/sam3 instead"):
            check_sam_model_id("facebook/sam3.1")

    def test_each_text_prompt_reaches_the_model_and_names_its_masks(self) -> None:
        prompts = []

        def processor(images, text, return_tensors):
            prompts.append(text)
            return _Batch(column=torch.tensor(10 * len(prompts)))

        def post_process(outputs, threshold, mask_threshold, target_sizes):
            mask = torch.zeros(1, *target_sizes[0], dtype=torch.long)
            mask[:, 10:40, int(outputs) : int(outputs) + 8] = 1
            return [{"masks": mask}]

        processor.post_process_instance_segmentation = post_process  # type: ignore[attr-defined]
        concepts = ["cat", "dog"]
        names = sam_predict._class_names_for(sam_predict.TEXT_MODE, concepts)
        writer = sam_predict.SamOutputWriter(self.root / "out", self.root, names)
        count = sam_predict._run_text(self.image, concepts, lambda column: column, processor, "cpu", writer)
        coco = json.loads(writer.close().read_text(encoding="utf-8"))
        self.assertEqual((count, prompts), (2, concepts))
        self.assertEqual([c["name"] for c in coco["categories"]], concepts)
        self.assertEqual([a["bbox"][0] for a in coco["annotations"]], [10, 20])

    def test_text_mode_loads_the_detector_and_refuses_fine_tuned_trackers(self) -> None:
        loaded = []

        def fake(name: str) -> SimpleNamespace:
            model = SimpleNamespace(eval=lambda: None, to=lambda device: None)
            return SimpleNamespace(from_pretrained=lambda *a, **k: loaded.append(name) or model)

        classes = {n: fake(n) for n in ("Sam3Model", "Sam3Processor", "Sam3TrackerModel", "Sam3TrackerProcessor")}
        config = SimpleNamespace(model_type="sam3_video")
        library = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **k: config), **classes)
        with patch.object(sam_predict, "import_sam_transformers", return_value=library):
            sam_predict._load_model_and_processor("facebook/sam3", "t", sam_predict.TEXT_MODE)
            sam_predict._load_model_and_processor("facebook/sam3", "t", "Auto (segment everything)")
            self.assertEqual(loaded, ["Sam3Model", "Sam3Processor", "Sam3TrackerModel", "Sam3TrackerProcessor"])
            config.model_type = "sam3_tracker"
            with self.assertRaisesRegex(ValueError, "cannot read text"):
                sam_predict._load_model_and_processor("runs/x", "t", sam_predict.TEXT_MODE)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "needs the 'sam' extra")
    def test_box_and_auto_modes_run_with_the_real_processor(self) -> None:
        import transformers

        config = transformers.Sam3TrackerConfig()
        tiny = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2}
        for key, value in {**tiny, "global_attn_indexes": [1]}.items():
            setattr(config.vision_config.backbone_config, key, value)
        torch.manual_seed(0)
        model = transformers.Sam3TrackerModel(config).eval()
        processor = transformers.Sam3TrackerProcessor(transformers.Sam3ImageProcessor())
        (self.root / "a.txt").write_text("1 0.5 0.5 0.4 0.4\n0 0.2 0.2 0.2 0.2", encoding="utf-8")
        writer = sam_predict.SamOutputWriter(self.root / "out", self.root)
        self.assertEqual(sam_predict._run_box(self.image, self.root, model, processor, "cpu", writer), 2)
        crops = processor.image_processor.generate_crop_boxes
        # 16 prompt points instead of 1024 keep this fast.
        with patch.object(
            type(processor.image_processor), "generate_crop_boxes",
            lambda _self, image, size, *_args, **_kwargs: crops(image, size, points_per_crop=4),
        ):
            self.assertGreaterEqual(sam_predict._run_auto(self.image, model, processor, "cpu", writer), 0)


if __name__ == "__main__":
    unittest.main()
