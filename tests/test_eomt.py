"""EoMT config, data, training and prediction, on a tiny random model (no downloads)."""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml
from PIL import Image

from yolomatic.cli import predict, upload
from yolomatic.config.generator import EoMTConfigGenerator
from yolomatic.config.parameters import parameters_for
from yolomatic.models.data import model_data_dict
from yolomatic.models.eomt import EOMT_VARIANTS, is_eomt_model
from yolomatic.utils import ml_dependencies, project

_HAS_TRANSFORMERS = all(importlib.util.find_spec(name) for name in ("transformers", "accelerate"))
needs_transformers = unittest.skipUnless(_HAS_TRANSFORMERS, "needs the 'eomt' extra")

SQUARE = [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75]
CORNER = [0.0, 0.0, 0.2, 0.0, 0.2, 0.2, 0.0, 0.2]


def make_yolo_dataset(root: Path, names: list[str], *, boxes: bool = False, val: bool = True) -> Path:
    """Three images per split: two objects, one object, none."""
    for split in ("train", "valid") if val else ("train",):
        for index, polygons in enumerate(([SQUARE, CORNER], [SQUARE], [])):
            image = root / split / "images" / f"{index}.png"
            label = root / split / "labels" / f"{index}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.full((60, 100, 3), 40 * (index + 1), dtype=np.uint8)).save(image)
            rows = [
                f"{i % len(names)} " + ("0.5 0.5 0.5 0.5" if boxes else " ".join(map(str, polygon)))
                for i, polygon in enumerate(polygons)
            ]
            label.write_text("\n".join(rows), encoding="utf-8")
    data = {"train": "train/images", "nc": len(names), "names": names, **({"val": "valid/images"} if val else {})}
    (root / "data.yaml").write_text(yaml.dump(data), encoding="utf-8")
    return root


def make_dense_copy(source: Path, target: Path, names: list[str]) -> Path:
    """The same dataset as mask PNGs, written the way the augmentation tool does."""
    from yolomatic.augmentation.engine import polygons_to_semantic_mask, write_semantic_mask
    from yolomatic.utils.semantic import semantic_class_names

    for split in ("train", "valid"):
        for image_path in sorted((source / split / "images").glob("*.png")):
            out = target / split / "images" / image_path.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(image_path.read_bytes())
            rows = (source / split / "labels" / f"{image_path.stem}.txt").read_text(encoding="utf-8").split("\n")
            parsed = [[float(v) for v in row.split()] for row in rows if row]
            mask = polygons_to_semantic_mask([r[1:] for r in parsed], [int(r[0]) for r in parsed], 100, 60, len(names))
            write_semantic_mask(target / split / "masks" / image_path.name, mask)
    out_names = semantic_class_names(names)
    data = {
        "train": "train/images", "val": "valid/images", "nc": len(out_names), "names": out_names,
        "task": "semantic", "masks_dir": "masks",
    }
    (target / "data.yaml").write_text(yaml.dump(data), encoding="utf-8")
    return target


class _InTempProject(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        (self.root / "pyproject.toml").touch()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)

    def config(self, dataset: Path, model: str = "EoMT-L-640-seg", **training) -> dict:
        config = EoMTConfigGenerator(str(dataset)).generate_config(model)
        config["clearml"] = {"enabled": False}
        config["training"].update({
            "input_size": 64, "epochs": 1, "grad_accum_steps": 2, "workers": 0, "device": "cpu", **training,
        })
        return config


class RegistryTest(unittest.TestCase):
    def test_every_variant_is_in_the_menu(self) -> None:
        from yolomatic.cli.run import get_model_menu

        listed = {row["Model"] for key in ("eomt-seg", "eomt-sem") for row in model_data_dict[key]}
        self.assertEqual(listed, set(EOMT_VARIANTS))
        self.assertTrue({"eomt-seg", "eomt-sem"} <= set(get_model_menu()))
        self.assertFalse(is_eomt_model("YOLO26n"))

    def test_missing_package_names_the_extra(self) -> None:
        error = ml_dependencies.MLDependencyError("missing")
        with mock.patch.object(ml_dependencies, "import_module_or_raise", side_effect=error):
            with self.assertRaisesRegex(ml_dependencies.MLDependencyError, r"yolomatic\[eomt\]"):
                ml_dependencies.import_eomt_transformers()


class ConfigTest(_InTempProject):
    def test_generated_training_keys_match_the_editor(self) -> None:
        dataset = make_yolo_dataset(self.root / "d", ["a", "b"])
        config = EoMTConfigGenerator(str(dataset)).generate_config("EoMT-L-1280-seg")
        self.assertEqual(set(config["training"]), {p.name for p in parameters_for("eomt", "segmentation")})
        self.assertEqual(config["training"]["input_size"], 1280)
        self.assertEqual(config["dataset"]["prepared_format"], "coco")
        self.assertEqual(config["dataset"]["classes"], ["a", "b"])

    def test_dense_masks_are_used_as_they_are(self) -> None:
        polygons = make_yolo_dataset(self.root / "p", ["a", "b"])
        dense = make_dense_copy(polygons, self.root / "m", ["a", "b"])
        config = EoMTConfigGenerator(str(dense)).generate_config("EoMT-L-512-sem")
        self.assertEqual(config["dataset"]["prepared_format"], "semantic_masks")
        self.assertEqual(config["dataset"]["prepared_dir"], str(dense))

    def test_box_only_dataset_warns_in_the_wizard(self) -> None:
        from yolomatic.cli import run

        dataset = make_yolo_dataset(self.root / "b", ["a"], boxes=True)
        for model in EOMT_VARIANTS:
            with mock.patch.object(run, "get_user_choice", return_value="Choose a Different Model") as choice:
                self.assertEqual(run.update_config(model, str(dataset)), run.CHANGE_MODEL)
            self.assertIn("polygons", choice.call_args.kwargs["text"])


class DiscoveryTest(_InTempProject):
    def _run(self, folder: str) -> Path:
        path = self.root / "runs" / "eomt" / "r1" / folder
        path.mkdir(parents=True)
        (path / "config.json").write_text("{}", encoding="utf-8")
        payload = {"task": "semantic", "model_type": "EoMT-L-512-sem", "classes": ["a"], "input_size": 64}
        (path.parent / project.EOMT_METADATA_FILE).write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_folder_is_offered_for_prediction_and_fine_tuning_but_not_upload(self) -> None:
        from yolomatic.cli.run import infer_finetune_profile_model

        checkpoint = self._run("checkpoint-5")
        (checkpoint / "rng_state.pth").touch()  # trainer state, not a model
        self.assertEqual(project.find_available_weights(self.root), [checkpoint])
        best = self._run("best") if not (checkpoint.parent / "best").exists() else checkpoint
        self.assertEqual(project.find_available_weights(self.root), [best])
        candidate = project.find_finetune_candidates(self.root)[0]
        self.assertEqual(candidate.task, "semantic")
        self.assertEqual(infer_finetune_profile_model(candidate), "EoMT-L-512-sem")
        self.assertEqual(predict.resolve_weight(self.root, "runs/eomt/r1/best", []), best)
        self.assertFalse(upload.is_uploadable_weight(best))

    def test_other_folders_are_still_rejected(self) -> None:
        (self.root / "other").mkdir()
        with self.assertRaises(FileNotFoundError):
            predict.resolve_weight(self.root, "other", [])


class DataTest(_InTempProject):
    def test_image_and_mask_stay_aligned_under_augmentation(self) -> None:
        import torch

        from yolomatic.trainers import eomt_trainer as et

        # The object is the only bright area, so the mask must cover exactly the bright pixels.
        pixels = np.zeros((60, 100, 3), dtype=np.uint8)
        pixels[20:41, 30:71] = 255
        path = self.root / "a.png"
        Image.fromarray(pixels).save(path)
        annotation = {"class_id": 0, "segmentation": [[30, 20, 70, 20, 70, 40, 30, 40]]}
        sample = et.Sample(path, (60, 100), [annotation])
        augment = {"scale_min": 0.5, "scale_max": 2.0, "flip_prob": 0.5}
        dataset = et.EoMTDataset([sample], "segmentation", 1, 128, augment)
        checked = 0
        for _ in range(60):
            item = dataset[0]
            if not len(item["class_labels"]) or item["mask_labels"].sum() < 50:
                continue  # cropped away, or only a sliver left
            corners = []
            for area in (item["pixel_values"][0] > 0, item["mask_labels"][0] > 0):
                points = area.nonzero()
                corners.append(torch.cat([points.min(0).values, points.max(0).values]))
            # Resizing blurs the image edge but not the mask edge, so allow two pixels.
            self.assertLessEqual(int((corners[0] - corners[1]).abs().max()), 2)
            checked += 1
            self.assertEqual(item["pixel_values"].shape, torch.Size([3, 128, 128]))
        self.assertGreater(checked, 10)

    def test_category_ids_become_contiguous_and_rle_is_read(self) -> None:
        from pycocotools import mask as mask_utils

        from yolomatic.trainers import eomt_trainer as et

        square = np.zeros((10, 10), dtype=np.uint8)
        square[2:5, 2:5] = 1
        rle = mask_utils.encode(np.asfortranarray(square))
        rle["counts"] = rle["counts"].decode()
        flat = square.flatten(order="F")
        edges = np.flatnonzero(np.diff(np.concatenate([[0], flat, [0]])))
        counts = np.diff(np.concatenate([[0], edges, [flat.size]])).tolist()
        coco = {
            "images": [{"id": 9, "file_name": "x.png", "width": 10, "height": 10}],
            "categories": [{"id": 90, "name": "z"}, {"id": 7, "name": "a"}],
            "annotations": [
                {"image_id": 9, "category_id": 90, "segmentation": rle},
                {"image_id": 9, "category_id": 7, "segmentation": {"size": [10, 10], "counts": counts}},
            ],
        }
        path = self.root / "c.json"
        path.write_text(json.dumps(coco), encoding="utf-8")
        annotations = et.load_coco_samples(path, self.root)[0].annotations
        self.assertEqual([a["class_id"] for a in annotations], [1, 0])
        for annotation in annotations:
            decoded = et.decode_segmentation(annotation["segmentation"], 10, 10)
            np.testing.assert_array_equal(decoded, square.astype(bool))

    def test_polygon_and_dense_datasets_give_the_same_targets(self) -> None:
        from yolomatic.trainers import eomt_trainer as et

        for names in (["a"], ["a", "b"]):
            with self.subTest(names=names):
                tag = str(len(names))
                polygons = make_yolo_dataset(self.root / f"p{tag}", names)
                dense = make_dense_copy(polygons, self.root / f"m{tag}", names)
                targets, labels = [], []
                for dataset in (polygons, dense):
                    section = EoMTConfigGenerator(str(dataset)).generate_config("EoMT-L-512-sem")["dataset"]
                    is_dense = section["prepared_format"] == "semantic_masks"
                    samples = sorted(et.load_split(section, "train"), key=lambda s: s.path.name)
                    targets.append([et.semantic_target(s, len(names)) for s in samples])
                    labels.append(et.label_names(section["classes"], "semantic", is_dense))
                self.assertEqual(len(targets[0]), 3)
                np.testing.assert_array_equal(targets[0], targets[1])
                self.assertEqual(labels[0], labels[1])
                self.assertEqual(int(np.max(targets[0])), len(labels[0]) - 1)

    def test_ignored_pixels_are_neither_trained_as_a_class_nor_scored(self) -> None:
        from yolomatic.trainers import eomt_trainer as et

        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[:4] = 255
        Image.fromarray(mask).save(self.root / "m.png")
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(self.root / "i.png")
        sample = et.Sample(self.root / "i.png", (8, 8), mask_path=self.root / "m.png")
        item = et.EoMTDataset([sample], "semantic", 1, 64)[0]
        self.assertEqual(item["class_labels"].tolist(), [0])
        evaluator = et.SemanticEvaluator([sample], ["background", "a"], 1)
        prediction = np.zeros((8, 8), dtype=np.uint8)
        prediction[:4] = 1  # wrong only where ignored
        evaluator.update(prediction, mask)
        self.assertEqual(evaluator.compute(), {"eval_miou": 1.0, "eval_pixel_accuracy": 1.0})


class MetricTest(unittest.TestCase):
    def test_miou_matches_the_benchmark_metric(self) -> None:
        from yolomatic.benchmark.metrics import semantic_metrics
        from yolomatic.trainers import eomt_trainer as et

        rng = np.random.default_rng(0)
        truth = [rng.integers(0, 3, (20, 30), dtype=np.uint8) for _ in range(3)]
        guess = [np.where(rng.random((20, 30)) < 0.7, t, 0).astype(np.uint8) for t in truth]
        evaluator = et.SemanticEvaluator([], ["a", "b", "background"], 2)
        for g, t in zip(guess, truth):
            evaluator.update(g, t)
        self.assertAlmostEqual(evaluator.compute()["eval_miou"], semantic_metrics(guess, truth, [0, 1, 2])["miou"])

    def test_perfect_overlapping_instances_score_full_map(self) -> None:
        import torch

        from yolomatic.trainers import eomt_trainer as et

        big, small = [[4, 4, 59, 4, 59, 59, 4, 59]], [[20, 20, 43, 20, 43, 43, 20, 43]]
        annotations = [{"class_id": 0, "segmentation": big}, {"class_id": 1, "segmentation": small}]
        sample = et.Sample(Path("unused"), (64, 64), annotations)
        masks = np.stack([et.decode_segmentation(a["segmentation"], 64, 64) for a in annotations])
        mask_logits = torch.from_numpy(masks).float() * 40 - 20
        class_logits = torch.tensor([[12.0, 0, 0], [0, 12.0, 0]])
        evaluator = et.InstanceEvaluator([sample], ["a", "b"])
        evaluator.add(0, mask_logits, class_logits, 64)
        self.assertAlmostEqual(evaluator.compute()["eval_map"], 1.0, places=3)


@needs_transformers
class ModelTest(_InTempProject):
    def tiny_checkpoint(self, labels: int = 80) -> str:
        """Same quirks as the published files: 80 classes, zeroed loss weights, no attention masking."""
        import torch
        from transformers import EomtDinov3Config, EomtDinov3ForUniversalSegmentation

        torch.manual_seed(0)
        model = EomtDinov3ForUniversalSegmentation(EomtDinov3Config(
            hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64, image_size=64,
            patch_size=16, num_queries=10, num_blocks=2, train_num_points=64, num_labels=labels,
        ))
        model.criterion.empty_weight.zero_()
        model.attn_mask_probs.fill_(-1)
        model.save_pretrained(self.root / "tiny")
        return str(self.root / "tiny")

    def train(self, config: dict) -> Path:
        from yolomatic.trainers import eomt_trainer as et

        path = self.root / "config.yaml"
        path.write_text(yaml.dump(config), encoding="utf-8")
        return et.train_from_config(path)

    def test_loss_is_finite_when_the_class_count_matches_the_checkpoint(self) -> None:
        import torch

        from yolomatic.trainers import eomt_trainer as et

        names = [f"c{i}" for i in range(80)]
        model = et.load_model(self.tiny_checkpoint(), names, 64)
        loss = model(
            pixel_values=torch.zeros(1, 3, 64, 64), mask_labels=[torch.ones(1, 64, 64)], class_labels=[torch.tensor([3])]
        ).loss
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(model.criterion.empty_weight[0]), 1.0)

    def test_head_is_kept_only_for_identical_classes(self) -> None:
        import torch

        from yolomatic.trainers import eomt_trainer as et

        source = self.tiny_checkpoint(3)
        first = et.load_model(source, ["a", "b", "c"], 64)
        first.save_pretrained(self.root / "abc")
        same = et.load_model(str(self.root / "abc"), ["a", "b", "c"], 128)
        other = et.load_model(str(self.root / "abc"), ["x", "y", "z"], 64)
        self.assertTrue(torch.equal(first.class_predictor.weight, same.class_predictor.weight))
        self.assertFalse(torch.equal(first.class_predictor.weight, other.class_predictor.weight))
        self.assertEqual(same.grid_size, (8, 8))

    def test_strategies_freeze_and_scale_the_right_blocks(self) -> None:
        from yolomatic.trainers import eomt_trainer as et

        model = et.load_model(self.tiny_checkpoint(), ["a"], 64)
        et.apply_strategy(model, "last_blocks")
        trained = {name for name, p in model.named_parameters() if p.requires_grad}
        self.assertFalse(any(n.startswith(("embeddings.", "layers.0.", "layers.1.")) for n in trained))
        self.assertTrue(any(n.startswith("layers.2.") for n in trained) and "query.weight" in trained)
        self.assertEqual(len(et.optimizer_groups(model, 1e-3, 0.1)), 1)
        et.apply_strategy(model, "full")
        self.assertEqual([g["lr"] for g in et.optimizer_groups(model, 1e-3, 0.1)], [1e-3, 1e-4])
        with self.assertRaises(ValueError):
            et.apply_strategy(model, "nope")

    def test_preprocessing_matches_the_official_processor(self) -> None:
        import torch
        from transformers import EomtImageProcessor

        from yolomatic.trainers import eomt_trainer as et

        rng = np.random.default_rng(0)
        for height, width in ((60, 100), (333, 500), (71, 64)):
            image = Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
            et._save_processor(self.root / "proc", 64)
            processor = EomtImageProcessor.from_pretrained(self.root / "proc")
            expected = processor(images=image, return_tensors="pt")["pixel_values"][0]
            actual = et.prepare_image(image, et.fit_geometry(height, width, 64), 64)
            self.assertEqual(actual.shape, expected.shape)
            self.assertLess(float(torch.abs(actual - expected).max()), 0.05)

    def test_train_evaluate_reload_and_predict(self) -> None:
        for model, metric, extra in (
            ("EoMT-L-640-seg", "eval_map", ".json"),
            ("EoMT-L-512-sem", "eval_miou", "_classes.png"),
        ):
            with self.subTest(model=model):
                dataset = make_yolo_dataset(self.root / f"data-{model}", ["a", "b"])
                config = self.config(dataset, model)
                config["model"]["base_model"] = self.tiny_checkpoint()
                best = self.train(config)
                state = json.loads(next(best.parent.glob("checkpoint-*/trainer_state.json")).read_text(encoding="utf-8"))
                self.assertTrue(any(metric in entry for entry in state["log_history"]))
                losses = [entry["eval_loss"] for entry in state["log_history"] if "eval_loss" in entry]
                self.assertTrue(losses and np.isfinite(losses).all())

                self.assertIn(best.resolve(), [p.resolve() for p in project.find_available_weights(self.root)])
                results = predict.run_folder_prediction(best, dataset / "valid" / "images", 0.0, 1)
                self.assertEqual([r.error for r in results], [None] * 3)
                output = results[0].output_dir
                assert output is not None
                self.assertEqual(len(list(output.glob("*.jpg"))), 3)
                arguments = ["--weight", str(best), "--source", str(dataset / "valid" / "images")]
                with mock.patch("sys.argv", ["yolomatic-predict", *arguments]):  # no --mode, no prompt
                    self.assertEqual(predict.main().exit_code, 0)
                self.assertTrue((output / f"0{extra}").exists())

                config["model"]["base_model"] = str(best)
                self.assertNotEqual(self.train(config), best)

    def test_training_without_validation_saves_the_last_model(self) -> None:
        config = self.config(make_yolo_dataset(self.root / "d", ["a"], val=False))
        config["model"]["base_model"] = self.tiny_checkpoint()
        self.assertTrue((self.train(config) / "model.safetensors").exists())

    def test_box_only_training_and_bad_sizes_stop_early(self) -> None:
        boxes = self.config(make_yolo_dataset(self.root / "b", ["a"], boxes=True))
        with self.assertRaisesRegex(ValueError, "bounding boxes alone"):
            self.train(boxes)
        polygons = self.config(make_yolo_dataset(self.root / "p", ["a"]), input_size=100)
        with self.assertRaisesRegex(ValueError, "multiple of 16"):
            self.train(polygons)

    def test_accumulated_loss_is_averaged(self) -> None:
        """Trainer can skip this division for models whose forward takes **kwargs, like this one."""
        dataset = make_yolo_dataset(self.root / "d", ["a"], val=False)
        logged = []
        for steps in (1, 3):
            config = self.config(dataset, grad_accum_steps=steps, scale_min=1.0, scale_max=1.0, flip_prob=0.0)
            config["training"]["learning_rate"] = 1e-9
            config["model"]["base_model"] = self.tiny_checkpoint()
            best = self.train(config)
            state = json.loads(next(best.parent.glob("checkpoint-*/trainer_state.json")).read_text(encoding="utf-8"))
            logged.append(np.mean([entry["loss"] for entry in state["log_history"] if "loss" in entry]))
        self.assertLess(abs(logged[0] - logged[1]) / logged[0], 0.3)

    def test_router_sends_eomt_configs_to_the_eomt_trainer(self) -> None:
        from yolomatic.trainers import eomt_trainer, yolo_trainer

        path = self.root / "c.yaml"
        path.write_text(yaml.dump({"settings": {"model_family": "eomt"}}), encoding="utf-8")
        with (
            mock.patch.object(eomt_trainer, "main", return_value=None) as entry,
            mock.patch("sys.argv", ["yolomatic-train", "--config", str(path)]),
        ):
            yolo_trainer.main()
        entry.assert_called_once()


if __name__ == "__main__":
    unittest.main()
