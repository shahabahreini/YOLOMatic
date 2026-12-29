from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import yaml

from yolomatic.cli.prepare_dataset import _discover_ndjson_files
from yolomatic.datasets.core import DatasetValidationError, detect_dataset_format
from yolomatic.datasets.prepare import (
    Annotation,
    ImageRecord,
    PrepareDatasetConfig,
    PrepareSplitConfig,
    object_size_bucket,
    prepare_dataset,
    resolve_versioned_output,
    split_records,
)
from yolomatic.utils.fs import UnsafePathError


class PrepareDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def _write_image(self, path: Path, value: int = 120) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((16, 16, 3), value, dtype=np.uint8)
        cv2.imwrite(str(path), image)

    def _write_yolo_dataset(self, root: Path, count: int = 6) -> None:
        (root / "data.yaml").write_text(
            "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 2\nnames: [cat, dog]\ntask: detect\n",
            encoding="utf-8",
        )
        for idx in range(count):
            split = "train" if idx < count else "valid"
            self._write_image(root / split / "images" / f"img_{idx}.jpg", value=80 + idx)
            label = root / split / "labels" / f"img_{idx}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            cls = idx % 2
            label.write_text(f"{cls} 0.500000 0.500000 0.250000 0.250000\n", encoding="utf-8")

    def test_resolve_versioned_output_auto_increments(self) -> None:
        output_root = self.tmp / "datasets"
        (output_root / "plants_v001").mkdir(parents=True)

        path, version = resolve_versioned_output(output_root, "plants")

        self.assertEqual(path, output_root / "plants_v002")
        self.assertEqual(version, 2)

    def test_prepare_yolo_to_yolo_detection_with_manifest(self) -> None:
        source = self.tmp / "source"
        source.mkdir()
        self._write_yolo_dataset(source, count=6)

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=source,
                output_root=self.tmp / "datasets",
                output_slug="prepared",
                output_format="YOLO Detection",
                split_config=PrepareSplitConfig(0.50, 0.25, 0.25),
                seed=3,
            )
        )

        out = Path(stats.output_path)
        self.assertEqual(out.name, "prepared_v001")
        self.assertTrue((out / "data.yaml").exists())
        self.assertTrue((out / "manifest.json").exists())
        self.assertTrue((out / "README.md").exists())
        data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
        self.assertEqual(data["train"], "train/images")
        self.assertEqual(data["val"], "valid/images")
        self.assertEqual(data["task"], "detect")
        self.assertEqual(stats.split_counts, {"train": 3, "valid": 1, "test": 2})
        self.assertEqual(len(list((out / "train" / "labels").glob("*.txt"))), 3)

    def test_overwrite_never_deletes_source_named_like_a_version(self) -> None:
        # Regression: a source called datasets/foo_v001 resolved to itself as the
        # versioned output, and --overwrite ran rmtree on it.
        output_root = self.tmp / "datasets"
        source = output_root / "foo_v001"
        source.mkdir(parents=True)
        self._write_yolo_dataset(source, count=4)
        before = sorted(p.relative_to(source) for p in source.rglob("*"))

        with self.assertRaises(UnsafePathError):
            prepare_dataset(
                PrepareDatasetConfig(
                    source_path=source,
                    output_root=output_root,
                    output_format="YOLO Detection",
                    split_config=PrepareSplitConfig(0.50, 0.25, 0.25),
                    overwrite=True,
                )
            )
        self.assertEqual(sorted(p.relative_to(source) for p in source.rglob("*")), before)

    def test_overwrite_replaces_latest_version(self) -> None:
        output_root = self.tmp / "datasets"
        for version in (1, 3):
            (output_root / f"plants_v{version:03d}").mkdir(parents=True)
        path, version = resolve_versioned_output(output_root, "plants", overwrite=True)
        self.assertEqual((path.name, version), ("plants_v003", 3))

    def test_failed_write_leaves_no_partial_version_and_data_yaml_has_final_path(self) -> None:
        source = self.tmp / "source"
        source.mkdir()
        self._write_yolo_dataset(source, count=6)
        output_root = self.tmp / "datasets"
        config = PrepareDatasetConfig(
            source_path=source,
            output_root=output_root,
            output_slug="prepared",
            output_format="YOLO Detection",
            split_config=PrepareSplitConfig(0.50, 0.25, 0.25),
        )
        with patch("yolomatic.datasets.prepare._write_readme", side_effect=RuntimeError("disk full")):
            with self.assertRaises(RuntimeError):
                prepare_dataset(config)
        self.assertEqual(list(output_root.iterdir()), [])

        stats = prepare_dataset(config)
        out = Path(stats.output_path)
        self.assertEqual(out.name, "prepared_v001")
        data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
        self.assertEqual(Path(data["path"]), out.resolve())

    def test_prepare_yolo_to_coco(self) -> None:
        source = self.tmp / "source"
        source.mkdir()
        self._write_yolo_dataset(source, count=4)

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=source,
                output_root=self.tmp / "datasets",
                output_slug="coco_ready",
                output_format="COCO",
                split_config=PrepareSplitConfig(0.50, 0.50, 0.0),
            )
        )

        out = Path(stats.output_path)
        train_json = out / "annotations" / "instances_train.json"
        self.assertTrue(train_json.exists())
        payload = json.loads(train_json.read_text(encoding="utf-8"))
        self.assertEqual(payload["categories"][0]["id"], 1)
        self.assertTrue((out / "valid" / "images").exists())

    def test_prepare_coco_to_yolo_normalizes_non_contiguous_category_ids(self) -> None:
        source = self.tmp / "coco"
        self._write_image(source / "train" / "images" / "a.jpg")
        ann_dir = source / "annotations"
        ann_dir.mkdir(parents=True)
        coco = {
            "images": [{"id": 10, "file_name": "train/images/a.jpg", "width": 16, "height": 16}],
            "categories": [{"id": 5, "name": "cat"}, {"id": 9, "name": "dog"}],
            "annotations": [{"id": 1, "image_id": 10, "category_id": 9, "bbox": [4, 4, 4, 4], "area": 16, "iscrowd": 0}],
        }
        (ann_dir / "instances_train.json").write_text(json.dumps(coco), encoding="utf-8")

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=source,
                output_root=self.tmp / "datasets",
                output_slug="from_coco",
                output_format="YOLO Detection",
                split_config=PrepareSplitConfig(1.0, 0.0, 0.0),
            )
        )

        label = next((Path(stats.output_path) / "train" / "labels").glob("*.txt"))
        self.assertTrue(label.read_text(encoding="utf-8").startswith("1 "))
        data = yaml.safe_load((Path(stats.output_path) / "data.yaml").read_text(encoding="utf-8"))
        self.assertEqual(data["names"], ["cat", "dog"])

    def test_prepare_ndjson_with_mocked_download(self) -> None:
        ndjson = self.tmp / "labels.ndjson"
        row = {
            "data_row": {"global_key": "test.jpg", "row_data": "https://example.com/test.jpg"},
            "projects": {
                "proj": {
                    "labels": [
                        {
                            "annotations": {
                                "objects": [
                                    {
                                        "name": "cat",
                                        "bounding_box": {"top": 4, "left": 4, "height": 4, "width": 4},
                                    }
                                ]
                            }
                        }
                    ]
                }
            },
        }
        ndjson.write_text(json.dumps(row), encoding="utf-8")

        with patch("requests.get") as mock_get:
            response = MagicMock()
            response.content = cv2.imencode(".jpg", np.full((16, 16, 3), 120, dtype=np.uint8))[1].tobytes()
            response.raise_for_status.return_value = None
            mock_get.return_value = response

            stats = prepare_dataset(
                PrepareDatasetConfig(
                    source_path=ndjson,
                    output_root=self.tmp / "datasets",
                    output_slug="ndjson_ready",
                    output_format="YOLO Detection",
                    split_config=PrepareSplitConfig(1.0, 0.0, 0.0),
                )
            )

        self.assertEqual(stats.source_format, "ndjson")
        self.assertEqual(stats.classes, ["cat"])
        self.assertTrue((Path(stats.output_path) / "train" / "labels" / "test.txt").exists())

    def test_prepare_ultralytics_ndjson_export_with_mocked_download(self) -> None:
        ndjson = self.tmp / "ultralytics.ndjson"
        rows = [
            {
                "type": "dataset",
                "task": "segment",
                "class_names": {"0": "vegetation"},
                "version": 4,
            },
            {
                "type": "image",
                "file": "tile.jpg",
                "url": "https://cdn.ul.run/example/tile.jpg",
                "width": 16,
                "height": 16,
                "annotations": {
                    "segments": [[0, 0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75]]
                },
            },
        ]
        ndjson.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

        with patch("requests.get") as mock_get:
            response = MagicMock()
            response.content = cv2.imencode(".jpg", np.full((16, 16, 3), 120, dtype=np.uint8))[1].tobytes()
            response.raise_for_status.return_value = None
            mock_get.return_value = response

            stats = prepare_dataset(
                PrepareDatasetConfig(
                    source_path=ndjson,
                    output_root=self.tmp / "datasets",
                    output_slug="ultralytics_ready",
                    output_format="YOLO Segmentation",
                    split_config=PrepareSplitConfig(1.0, 0.0, 0.0),
                    max_workers=2,
                    use_multiprocessing=True,
                )
            )

        self.assertEqual(stats.source_format, "ndjson")
        self.assertEqual(stats.classes, ["vegetation"])
        manifest = json.loads((Path(stats.output_path) / "manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["use_multiprocessing"])
        self.assertEqual(manifest["max_workers"], 2)
        label = Path(stats.output_path) / "train" / "labels" / "tile.txt"
        self.assertTrue(label.exists())
        self.assertTrue(label.read_text(encoding="utf-8").startswith("0 0.250000 0.250000"))

    def test_prepare_ultralytics_pose_ndjson_to_yolo_and_coco_pose(self) -> None:
        ndjson = self.tmp / "pose.ndjson"
        rows = [
            {
                "type": "dataset",
                "task": "pose",
                "class_names": {"0": "pole"},
                "kpt_shape": [1, 3],
                "flip_idx": [0],
            },
            {
                "type": "image",
                "file": "pole.jpg",
                "url": "https://cdn.ul.run/example/pole.jpg",
                "width": 16,
                "height": 16,
                "split": "train",
                "annotations": {"pose": [[0, 0.5, 0.5, 0.25, 0.25, 0.5, 0.5, 2]]},
            },
        ]
        ndjson.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

        with patch("requests.get") as mock_get:
            response = MagicMock()
            response.content = cv2.imencode(".jpg", np.full((16, 16, 3), 120, dtype=np.uint8))[1].tobytes()
            response.raise_for_status.return_value = None
            mock_get.return_value = response
            yolo_stats = prepare_dataset(
                PrepareDatasetConfig(
                    source_path=ndjson,
                    output_root=self.tmp / "datasets",
                    output_slug="pose_yolo",
                    output_format="YOLO Pose",
                    split_config=PrepareSplitConfig(1.0, 0.0, 0.0),
                )
            )
            coco_stats = prepare_dataset(
                PrepareDatasetConfig(
                    source_path=ndjson,
                    output_root=self.tmp / "datasets",
                    output_slug="pose_coco",
                    output_format="COCO Pose",
                    split_config=PrepareSplitConfig(1.0, 0.0, 0.0),
                )
            )

        yolo_root = Path(yolo_stats.output_path)
        yolo_data = yaml.safe_load((yolo_root / "data.yaml").read_text())
        self.assertEqual(yolo_data["task"], "pose")
        self.assertEqual(yolo_data["kpt_shape"], [1, 3])
        self.assertEqual(len((yolo_root / "train" / "labels" / "pole.txt").read_text().split()), 8)

        coco_root = Path(coco_stats.output_path)
        coco = json.loads((coco_root / "annotations" / "instances_train.json").read_text())
        self.assertEqual(coco["annotations"][0]["keypoints"], [8.0, 8.0, 2])
        self.assertEqual(coco["annotations"][0]["num_keypoints"], 1)
        self.assertEqual(coco["categories"][0]["keypoints"], ["kpt_0"])

    def test_split_records_is_deterministic_and_preserves_counts(self) -> None:
        records = [
            ImageRecord(Path(f"img_{idx}.jpg"), f"img_{idx}.jpg", 10, 10, [Annotation(idx % 2, bbox=[0.5, 0.5, 0.1, 0.1])])
            for idx in range(10)
        ]

        first = split_records(records, PrepareSplitConfig(0.60, 0.20, 0.20), seed=99)
        second = split_records(records, PrepareSplitConfig(0.60, 0.20, 0.20), seed=99)

        self.assertEqual({key: [r.file_name for r in value] for key, value in first.items()}, {key: [r.file_name for r in value] for key, value in second.items()})
        self.assertEqual({key: len(value) for key, value in first.items()}, {"train": 6, "valid": 2, "test": 2})

    def test_smart_split_reports_progress(self) -> None:
        records = [
            ImageRecord(Path(f"img_{idx}.jpg"), f"img_{idx}.jpg", 10, 10, [Annotation(idx % 2, bbox=[0.5, 0.5, 0.1, 0.1])])
            for idx in range(20)
        ]
        events: list[tuple[int, int, str]] = []

        split_records(
            records,
            PrepareSplitConfig(0.60, 0.20, 0.20),
            seed=99,
            strategy="smart_balanced",
            progress_callback=lambda current, total, message: events.append((current, total, message)),
        )

        self.assertTrue(any("Preparing smart split" in message for _, _, message in events))
        self.assertEqual(events[-1][0], 20)
        self.assertEqual(events[-1][1], 20)
        self.assertIn("Smart balanced split assignment", events[-1][2])

    def test_smart_split_writes_object_size_diagnostics(self) -> None:
        source = self.tmp / "smart"
        source.mkdir()
        (source / "data.yaml").write_text(
            "path: .\ntrain: train/images\nnc: 2\nnames: [small, large]\ntask: detect\n",
            encoding="utf-8",
        )
        for idx in range(12):
            self._write_image(source / "train" / "images" / f"img_{idx}.jpg", value=70 + idx)
            label = source / "train" / "labels" / f"img_{idx}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            if idx < 6:
                label.write_text("0 0.500000 0.500000 0.050000 0.050000\n", encoding="utf-8")
            else:
                label.write_text("1 0.500000 0.500000 0.500000 0.500000\n", encoding="utf-8")

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=source,
                output_root=self.tmp / "datasets",
                output_slug="smart_ready",
                split_config=PrepareSplitConfig(0.50, 0.25, 0.25),
                split_strategy="smart_balanced",
            )
        )

        manifest = json.loads((Path(stats.output_path) / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["split_strategy"], "smart_balanced")
        self.assertEqual(manifest["split_diagnostics"]["strategy"], "smart_balanced")
        self.assertEqual(manifest["split_diagnostics"]["train"]["image_count"], 6)
        self.assertEqual(manifest["split_diagnostics"]["valid"]["image_count"], 3)
        self.assertEqual(manifest["split_diagnostics"]["test"]["image_count"], 3)
        for split in ("valid", "test"):
            counts = manifest["split_diagnostics"][split]["object_size_counts"]
            self.assertGreater(counts["small"], 0)
            self.assertGreater(counts["large"], 0)

    def test_object_size_bucket_uses_normalized_area(self) -> None:
        self.assertEqual(object_size_bucket(Annotation(0, bbox=[0.5, 0.5, 0.05, 0.05]), 100, 100), "small")
        self.assertEqual(object_size_bucket(Annotation(0, bbox=[0.5, 0.5, 0.15, 0.15]), 100, 100), "medium")
        self.assertEqual(object_size_bucket(Annotation(0, bbox=[0.5, 0.5, 0.40, 0.40]), 100, 100), "large")

    def test_discover_ndjson_files_checks_project_root_and_datasets(self) -> None:
        root_export = self.tmp / "labelbox.ndjson"
        nested_export = self.tmp / "datasets" / "weeds" / "export.ndjson"
        ignored_export = self.tmp / "other" / "export.ndjson"
        hidden_export = self.tmp / "datasets" / ".download.ndjson"
        for path in (root_export, nested_export, ignored_export, hidden_export):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")

        discovered = _discover_ndjson_files(self.tmp)

        self.assertEqual(discovered, [nested_export, root_export])

    def test_data_yaml_omits_test_when_test_split_is_zero(self) -> None:
        source = self.tmp / "source"
        source.mkdir()
        self._write_yolo_dataset(source, count=4)

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=source,
                output_root=self.tmp / "datasets",
                output_slug="no_test",
                output_format="YOLO Detection",
                split_config=PrepareSplitConfig(0.75, 0.25, 0.0),
            )
        )

        data = yaml.safe_load((Path(stats.output_path) / "data.yaml").read_text(encoding="utf-8"))
        self.assertIn("train", data)
        self.assertIn("val", data)
        self.assertNotIn("test", data)
        self.assertFalse((Path(stats.output_path) / "test" / "images").exists())

    def test_ndjson_rejects_non_http_url_scheme(self) -> None:
        ndjson = self.tmp / "labels.ndjson"
        row = {
            "data_row": {"global_key": "leak.jpg", "row_data": "file:///etc/passwd"},
            "projects": {},
        }
        ndjson.write_text(json.dumps(row), encoding="utf-8")

        with patch("requests.get") as mock_get:
            # Should never be called because scheme is rejected.
            mock_get.side_effect = AssertionError("file:// must not be requested")
            with self.assertRaises(Exception):
                prepare_dataset(
                    PrepareDatasetConfig(
                        source_path=ndjson,
                        output_root=self.tmp / "datasets",
                        output_slug="leak",
                        output_format="YOLO Detection",
                        split_config=PrepareSplitConfig(1.0, 0.0, 0.0),
                    )
                )

    def test_ndjson_download_retries_on_transient_failure(self) -> None:
        from yolomatic.datasets.prepare import _download_ndjson_image

        target = self.tmp / "img.jpg"
        good = MagicMock()
        good.content = b"jpeg"
        good.raise_for_status.return_value = None
        bad = MagicMock()
        bad.raise_for_status.side_effect = __import__("requests").ConnectionError("boom")

        with patch("requests.get", side_effect=[bad, good]) as mock_get, patch("time.sleep"):
            ok, reason = _download_ndjson_image("https://example.com/img.jpg", target, retries=2)

        self.assertTrue(ok)
        self.assertIsNone(reason)
        self.assertEqual(mock_get.call_count, 2)
        self.assertEqual(target.read_bytes(), b"jpeg")


class DatasetSummaryCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.patcher = patch("yolomatic.datasets.core.project_root", return_value=self.tmp)
        self.patcher.start()

    def tearDown(self) -> None:
        self.patcher.stop()
        shutil.rmtree(self.tmp)

    def _write_yolo_dataset(self, root: Path) -> None:
        (root / "data.yaml").write_text(
            "path: .\ntrain: train/images\nnc: 1\nnames: [cat]\ntask: detect\n",
            encoding="utf-8",
        )
        img = root / "train" / "images" / "img.jpg"
        img.parent.mkdir(parents=True, exist_ok=True)
        img.write_text("dummy image", encoding="utf-8")
        label = root / "train" / "labels" / "img.txt"
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    def test_summarize_dataset_cache_creation_and_hit(self) -> None:
        from yolomatic.datasets.core import summarize_dataset

        dataset_path = self.tmp / "my_test_dataset"
        dataset_path.mkdir()
        self._write_yolo_dataset(dataset_path)

        # First call: computes and caches
        summary1 = summarize_dataset(dataset_path)
        self.assertEqual(summary1.image_count, 1)
        self.assertEqual(summary1.annotation_count, 1)

        # Verify cache file exists
        cache_files = list((self.tmp / "datasets" / ".yolomatic_cache" / "summaries").glob("*.json"))
        self.assertEqual(len(cache_files), 1)

        # Prove the second run is served from cache: the summary body
        # (_summarize_yolo) must never execute again.
        with patch(
            "yolomatic.datasets.core._summarize_yolo",
            side_effect=AssertionError("Should load from cache"),
        ):
            summary2 = summarize_dataset(dataset_path)
            self.assertEqual(summary2.image_count, 1)
            self.assertEqual(summary2.annotation_count, 1)
            self.assertEqual(summary2.total_size_bytes, summary1.total_size_bytes)

    def test_cache_invalidated_by_image_added_under_images_dir(self) -> None:
        from yolomatic.datasets.core import summarize_dataset

        dataset_path = self.tmp / "growing_dataset"
        dataset_path.mkdir()
        self._write_yolo_dataset(dataset_path)

        summary1 = summarize_dataset(dataset_path)
        self.assertEqual(summary1.image_count, 1)

        (dataset_path / "train" / "images" / "img2.jpg").write_text("dummy 2", encoding="utf-8")
        (dataset_path / "train" / "labels" / "img2.txt").write_text(
            "0 0.5 0.5 0.1 0.1\n", encoding="utf-8"
        )

        summary2 = summarize_dataset(dataset_path)
        self.assertEqual(summary2.image_count, 2)
        self.assertEqual(summary2.annotation_count, 2)

    def test_cache_invalidated_by_label_edit(self) -> None:
        from yolomatic.datasets.core import summarize_dataset

        dataset_path = self.tmp / "edited_dataset"
        dataset_path.mkdir()
        self._write_yolo_dataset(dataset_path)

        summary1 = summarize_dataset(dataset_path)
        self.assertEqual(summary1.annotation_count, 1)

        (dataset_path / "train" / "labels" / "img.txt").write_text(
            "0 0.5 0.5 0.2 0.2\n0 0.25 0.25 0.1 0.1\n", encoding="utf-8"
        )

        summary2 = summarize_dataset(dataset_path)
        self.assertEqual(summary2.annotation_count, 2)

    def test_cache_dir_anchored_at_project_root_not_cwd(self) -> None:
        import os as _os

        from yolomatic.datasets.core import summarize_dataset

        dataset_path = self.tmp / "anchored_dataset"
        dataset_path.mkdir()
        self._write_yolo_dataset(dataset_path)

        other_cwd = Path(tempfile.mkdtemp())
        old_cwd = Path.cwd()
        try:
            _os.chdir(other_cwd)
            summarize_dataset(dataset_path)
            self.assertFalse((other_cwd / "datasets").exists())
        finally:
            _os.chdir(old_cwd)
            shutil.rmtree(other_cwd, ignore_errors=True)

        cache_files = list((self.tmp / "datasets" / ".yolomatic_cache" / "summaries").glob("*.json"))
        self.assertGreaterEqual(len(cache_files), 1)


class PreparePoseTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def _write_image(self, path: Path, value: int = 120) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.full((16, 16, 3), value, dtype=np.uint8))

    def _write_pose_dataset(self, root: Path, count: int = 6, kpt_shape=(2, 3)) -> None:
        k, ndim = kpt_shape
        root.mkdir(parents=True, exist_ok=True)
        (root / "data.yaml").write_text(
            "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\n"
            f"nc: 1\nnames: [person]\ntask: pose\nkpt_shape: [{k}, {ndim}]\n",
            encoding="utf-8",
        )
        # One keypoint row per image: bbox + K keypoints (x y [v]).
        kpts = " ".join(["0.400000 0.400000 2.000000" if ndim == 3 else "0.400000 0.400000"] * k)
        for idx in range(count):
            self._write_image(root / "train" / "images" / f"img_{idx}.jpg", value=80 + idx)
            label = root / "train" / "labels" / f"img_{idx}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text(f"0 0.500000 0.500000 0.250000 0.250000 {kpts}\n", encoding="utf-8")

    def test_prepare_pose_to_yolo_pose_preserves_keypoints(self) -> None:
        source = self.tmp / "source"
        self._write_pose_dataset(source, count=6)

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=source,
                output_root=self.tmp / "datasets",
                output_slug="pose_ready",
                output_format="YOLO Pose",
                split_config=PrepareSplitConfig(0.5, 0.5, 0.0),
                seed=1,
            )
        )

        out = Path(stats.output_path)
        data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
        self.assertEqual(data["task"], "pose")
        self.assertEqual(data["kpt_shape"], [2, 3])
        label = next((out / "train" / "labels").glob("*.txt"))
        tokens = label.read_text(encoding="utf-8").split()
        # class + bbox(4) + 2 keypoints * 3 dims = 11 tokens
        self.assertEqual(len(tokens), 11)

    def test_prepare_pose_to_coco_emits_keypoints(self) -> None:
        source = self.tmp / "source"
        self._write_pose_dataset(source, count=4)

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=source,
                output_root=self.tmp / "datasets",
                output_slug="pose_coco",
                output_format="COCO",
                split_config=PrepareSplitConfig(0.5, 0.5, 0.0),
            )
        )

        out = Path(stats.output_path)
        payload = json.loads((out / "annotations" / "instances_train.json").read_text(encoding="utf-8"))
        self.assertIn("keypoints", payload["categories"][0])
        ann = payload["annotations"][0]
        self.assertIn("keypoints", ann)
        self.assertEqual(ann["num_keypoints"], 2)
        self.assertEqual(len(ann["keypoints"]), 6)

    def test_prepare_pose_output_blocks_detection_only_source(self) -> None:
        source = self.tmp / "det"
        source.mkdir(parents=True, exist_ok=True)
        (source / "data.yaml").write_text(
            "path: .\ntrain: train/images\nval: valid/images\nnc: 1\nnames: [thing]\ntask: detect\n",
            encoding="utf-8",
        )
        self._write_image(source / "train" / "images" / "a.jpg")
        (source / "train" / "labels").mkdir(parents=True, exist_ok=True)
        (source / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        with self.assertRaises(DatasetValidationError):
            prepare_dataset(
                PrepareDatasetConfig(
                    source_path=source,
                    output_root=self.tmp / "datasets",
                    output_slug="should_fail",
                    output_format="YOLO Pose",
                )
            )


class SplitDiscoveryTest(unittest.TestCase):
    """Union split discovery: data.yaml keys + conventional folders on disk."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp)

    def _write_image(self, path: Path, value: int = 120) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.full((16, 16, 3), value, dtype=np.uint8)
        cv2.imwrite(str(path), image)

    def _write_label(self, path: Path, row: str = "0 0.5 0.5 0.25 0.25\n") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(row, encoding="utf-8")

    def _write_split(self, root: Path, split: str, count: int = 1) -> None:
        for idx in range(count):
            self._write_image(root / split / "images" / f"{split}_{idx}.jpg", value=60 + idx)
            self._write_label(root / split / "labels" / f"{split}_{idx}.txt")

    def test_resolve_dataset_paths_relative_and_roboflow(self) -> None:
        from yolomatic.datasets.core import _resolve_dataset_paths

        base = self.tmp / "ds"
        (base / "train" / "images").mkdir(parents=True)

        self.assertEqual(
            _resolve_dataset_paths(base, "train/images"),
            [(base / "train" / "images").resolve()],
        )
        # Roboflow quirk: '../train/images' means './train/images'.
        self.assertEqual(
            _resolve_dataset_paths(base, "../train/images"),
            [(base / "train" / "images").resolve()],
        )
        # Multi-level '../../' is stripped entirely.
        self.assertEqual(
            _resolve_dataset_paths(base, "../../train/images"),
            [(base / "train" / "images").resolve()],
        )

    def test_resolve_dataset_paths_list_and_path_root(self) -> None:
        from yolomatic.datasets.core import _resolve_dataset_paths

        base = self.tmp / "ds"
        (base / "train" / "images").mkdir(parents=True)
        (base / "extra" / "images").mkdir(parents=True)
        other = self.tmp / "other"
        (other / "train" / "images").mkdir(parents=True)

        self.assertEqual(
            _resolve_dataset_paths(base, ["train/images", "extra/images"]),
            [(base / "train" / "images").resolve(), (base / "extra" / "images").resolve()],
        )
        # The yaml `path:` root wins over base-relative resolution.
        self.assertEqual(
            _resolve_dataset_paths(base, "train/images", path_root=other),
            [(other / "train" / "images").resolve()],
        )
        # Nothing exists: the yaml-relative interpretation is still returned so
        # callers can warn about a concrete path.
        self.assertEqual(
            _resolve_dataset_paths(base, "nope/images"),
            [(base / "nope" / "images").resolve()],
        )

    def test_discover_includes_disk_only_split_with_warning(self) -> None:
        from yolomatic.datasets.core import discover_split_dirs

        root = self.tmp / "ds"
        self._write_split(root, "train")
        self._write_split(root, "test")
        data = {"train": "train/images"}

        warnings: list[str] = []
        result = discover_split_dirs(root, data, warnings=warnings)

        self.assertEqual(result["train"], [(root / "train" / "images").resolve()])
        self.assertEqual(result["test"], [(root / "test" / "images").resolve()])
        self.assertTrue(any("not referenced" in w for w in warnings))

    def test_discover_warns_on_missing_yaml_dir_and_uses_disk(self) -> None:
        from yolomatic.datasets.core import discover_split_dirs

        root = self.tmp / "ds"
        self._write_split(root, "train")
        data = {"train": "missing/images"}

        warnings: list[str] = []
        result = discover_split_dirs(root, data, warnings=warnings)

        self.assertTrue(any("missing" in w for w in warnings))
        self.assertEqual(result["train"], [(root / "train" / "images").resolve()])

    def test_discover_pools_val_and_valid_keys(self) -> None:
        from yolomatic.datasets.core import discover_split_dirs

        root = self.tmp / "ds"
        self._write_image(root / "val_a" / "images" / "a.jpg")
        self._write_image(root / "val_b" / "images" / "b.jpg")
        data = {"val": "val_a/images", "valid": "val_b/images"}

        result = discover_split_dirs(root, data)

        self.assertEqual(
            sorted(result["val"]),
            sorted([(root / "val_a" / "images").resolve(), (root / "val_b" / "images").resolve()]),
        )

    def test_prepare_pools_disk_only_test_split(self) -> None:
        root = self.tmp / "source"
        self._write_split(root, "train", count=2)
        self._write_split(root, "valid", count=1)
        self._write_split(root, "test", count=2)
        (root / "data.yaml").write_text(
            "train: train/images\nval: valid/images\nnc: 1\nnames: [cat]\ntask: detect\n",
            encoding="utf-8",
        )

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=root,
                output_root=self.tmp / "datasets",
                output_slug="pooled",
                output_format="YOLO Detection",
                split_config=PrepareSplitConfig(1.0, 0.0, 0.0),
            )
        )

        self.assertEqual(stats.total_images, 5)
        self.assertTrue(any("not referenced" in w for w in stats.warnings))

    def test_prepare_without_data_yaml(self) -> None:
        root = self.tmp / "source"
        self._write_split(root, "train", count=2)
        self._write_split(root, "valid", count=1)

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=root,
                output_root=self.tmp / "datasets",
                output_slug="noyaml",
                output_format="YOLO Detection",
                split_config=PrepareSplitConfig(1.0, 0.0, 0.0),
            )
        )

        self.assertEqual(stats.total_images, 3)
        self.assertEqual(stats.classes, ["class_0"])
        self.assertTrue(any("No data.yaml" in w for w in stats.warnings))

    def test_prepare_warns_about_orphaned_labels(self) -> None:
        root = self.tmp / "source"
        self._write_split(root, "train", count=1)
        self._write_label(root / "train" / "labels" / "ghost.txt")
        (root / "data.yaml").write_text(
            "train: train/images\nnc: 1\nnames: [cat]\ntask: detect\n",
            encoding="utf-8",
        )

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=root,
                output_root=self.tmp / "datasets",
                output_slug="orphans",
                output_format="YOLO Detection",
                split_config=PrepareSplitConfig(1.0, 0.0, 0.0),
            )
        )

        self.assertTrue(any("no matching image" in w for w in stats.warnings))

    def test_prepare_dataset_handles_non_utf8_label_bytes(self) -> None:
        root = self.tmp / "non_utf8_source"
        root.mkdir()
        (root / "data.yaml").write_bytes(
            b"path: .\ntrain: images\nnc: 2\nnames: [cat, dog]\ntask: detect # comment \x97\n"
        )
        for idx in range(4):
            self._write_image(root / "images" / f"img_{idx}.jpg", value=100 + idx)
            label = root / "labels" / f"img_{idx}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            cls = idx % 2
            # Byte 0x97 simulates Windows-1252 / CP1252 character in label comments/lines
            label.write_bytes(f"{cls} 0.5 0.5 0.25 0.25 # note \x97\n".encode("latin-1"))

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=root,
                output_root=self.tmp / "datasets",
                output_slug="non_utf8_out",
                output_format="YOLO Detection",
                split_config=PrepareSplitConfig(0.5, 0.25, 0.25),
                split_strategy="smart_balanced",
                seed=42,
            )
        )

        self.assertEqual(stats.total_images, 4)
        self.assertEqual(stats.split_diagnostics["strategy"], "smart_balanced")

    def test_prepare_dataset_reports_initialization_progress(self) -> None:
        root = self.tmp / "progress_source"
        root.mkdir()
        (root / "data.yaml").write_text("train: images\nnc: 1\nnames: [cat]\ntask: detect\n", encoding="utf-8")
        for idx in range(6):
            img_path = root / "images" / f"img_{idx}.jpg"
            img_path.parent.mkdir(parents=True, exist_ok=True)
            img_path.write_bytes(b"dummy")
            label_path = root / "labels" / f"img_{idx}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("0 0.5 0.5 0.25 0.25\n", encoding="utf-8")

        messages: list[str] = []

        def callback(current: int, total: int, msg: str) -> None:
            messages.append(msg)

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=root,
                output_root=self.tmp / "datasets",
                output_slug="progress_out",
                output_format="YOLO Detection",
                split_config=PrepareSplitConfig(0.5, 0.25, 0.25),
                seed=42,
            ),
            progress_callback=callback,
        )

        self.assertEqual(stats.total_images, 6)
        self.assertTrue(any("Discovering" in m for m in messages))
        self.assertTrue(any("Scanning dataset records" in m for m in messages))

    def test_prepare_dataset_multiprocessing_yolo(self) -> None:
        root = self.tmp / "mp_source"
        root.mkdir()
        (root / "data.yaml").write_text("train: images\nnc: 2\nnames: [cat, dog]\ntask: detect\n", encoding="utf-8")
        for idx in range(8):
            img_path = root / "images" / f"img_{idx}.jpg"
            img_path.parent.mkdir(parents=True, exist_ok=True)
            img_path.write_bytes(b"dummy")
            label_path = root / "labels" / f"img_{idx}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text(f"{idx % 2} 0.5 0.5 0.25 0.25\n", encoding="utf-8")

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=root,
                output_root=self.tmp / "datasets",
                output_slug="mp_out",
                output_format="YOLO Detection",
                split_config=PrepareSplitConfig(0.5, 0.25, 0.25),
                max_workers=4,
                use_multiprocessing=True,
                seed=42,
            )
        )

        self.assertEqual(stats.total_images, 8)
        manifest = json.loads((Path(stats.output_path) / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["use_multiprocessing"], True)
        self.assertEqual(manifest["max_workers"], 4)

    def test_prepare_dataset_no_duplicate_scans_across_nested_dirs(self) -> None:
        root = self.tmp / "nested_source"
        root.mkdir()
        (root / "data.yaml").write_text("train: images\nval: images/sub\nnc: 1\nnames: [item]\ntask: detect\n", encoding="utf-8")
        img_path = root / "images" / "sub" / "tile_001.png"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        img_path.write_bytes(b"dummy")
        lbl_path = root / "labels" / "sub" / "tile_001.txt"
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        stats = prepare_dataset(
            PrepareDatasetConfig(
                source_path=root,
                output_root=self.tmp / "datasets",
                output_slug="nested_out",
                output_format="YOLO Detection",
                split_config=PrepareSplitConfig(0.5, 0.5, 0.0),
                seed=42,
            )
        )

        out_path = Path(stats.output_path)
        written_images = list(out_path.rglob("*.png"))
        self.assertEqual(stats.total_images, 1)
        self.assertEqual(len(written_images), 1)
        self.assertNotIn("_0002", written_images[0].name)

    def test_discover_split_dirs_does_not_double_count_when_data_yaml_is_present(self) -> None:
        root = self.tmp / "authoritative_source"
        root.mkdir()
        (root / "train" / "images").mkdir(parents=True)
        (root / "images" / "train").mkdir(parents=True)
        (root / "data.yaml").write_text("train: train/images\nnc: 1\nnames: [item]\ntask: detect\n", encoding="utf-8")
        
        warnings: list[str] = []
        from yolomatic.datasets.core import discover_split_dirs
        split_dirs = discover_split_dirs(root, {"train": "train/images"}, warnings=warnings)

        self.assertEqual(split_dirs["train"], [(root / "train" / "images").resolve()])
        self.assertEqual(warnings, [])

    def test_target_counts_prevents_val_starvation_on_small_datasets(self) -> None:
        from yolomatic.datasets.prepare import _target_counts
        # 3 items with 80/20 train/val:
        counts = _target_counts(3, PrepareSplitConfig(train_ratio=0.8, val_ratio=0.2, test_ratio=0.0))
        self.assertEqual(counts["valid"], 1)
        self.assertEqual(counts["train"], 2)
        self.assertEqual(counts["test"], 0)

        # 4 items with 80/20 train/val:
        counts4 = _target_counts(4, PrepareSplitConfig(train_ratio=0.8, val_ratio=0.2, test_ratio=0.0))
        self.assertEqual(counts4["valid"], 1)
        self.assertEqual(counts4["train"], 3)

        # 2 items with 80/20 train/val:
        counts2 = _target_counts(2, PrepareSplitConfig(train_ratio=0.8, val_ratio=0.2, test_ratio=0.0))
        self.assertEqual(counts2["valid"], 1)
        self.assertEqual(counts2["train"], 1)

    def test_read_yolo_annotations_filters_degenerate_bboxes(self) -> None:
        from yolomatic.datasets.prepare import _read_yolo_annotations
        img_dir = self.tmp / "images"
        lbl_dir = self.tmp / "labels"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)

        img_path = img_dir / "test.jpg"
        img_path.write_bytes(b"dummy")
        lbl_path = lbl_dir / "test.txt"
        # 1st: valid, 2nd: w <= 0, 3rd: h <= 0, 4th: valid
        lbl_path.write_text(
            "0 0.5 0.5 0.2 0.2\n"
            "0 0.5 0.5 0.0 0.2\n"
            "0 0.5 0.5 0.2 -0.1\n"
            "1 0.4 0.4 0.3 0.3\n",
            encoding="utf-8",
        )

        warnings: list[str] = []
        anns, b_hits, s_hits, p_hits = _read_yolo_annotations(img_path, img_dir, lbl_dir, warnings)
        self.assertEqual(len(anns), 2)
        self.assertEqual(b_hits, 2)
        self.assertEqual(anns[0].class_id, 0)
        self.assertEqual(anns[1].class_id, 1)
        self.assertTrue(any("degenerate YOLO bbox" in w for w in warnings))

    def test_read_coco_records_filters_degenerate_bboxes(self) -> None:
        from yolomatic.datasets.prepare import _read_coco_records
        coco_dir = self.tmp / "coco_source"
        coco_dir.mkdir(parents=True)
        img_path = coco_dir / "sample.jpg"
        self._write_image(img_path)

        coco_data = {
            "categories": [{"id": 1, "name": "cat"}],
            "images": [{"id": 10, "file_name": "sample.jpg", "width": 100, "height": 100}],
            "annotations": [
                {"id": 1, "image_id": 10, "category_id": 1, "bbox": [10, 10, 20, 20]},
                {"id": 2, "image_id": 10, "category_id": 1, "bbox": [10, 10, 0, 20]},
                {"id": 3, "image_id": 10, "category_id": 1, "bbox": [10, 10, 20, -5]},
            ],
        }
        (coco_dir / "_annotations.coco.json").write_text(json.dumps(coco_data), encoding="utf-8")

        warnings: list[str] = []
        records, classes, task, _ = _read_coco_records(coco_dir, warnings)
        self.assertEqual(len(records), 1)
        self.assertEqual(len(records[0].annotations), 1)
        self.assertEqual(records[0].annotations[0].bbox, [0.2, 0.2, 0.2, 0.2])
        self.assertTrue(any("degenerate COCO bbox" in w for w in warnings))

    def test_single_root_annotations_json_is_a_coco_dataset(self) -> None:
        # The layout ZenLabel exports, and convert_ndjson without a split.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            images = []
            for index in range(3):
                name = f"train/{index}.jpg"
                target = source / "images" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(target), np.zeros((80, 100, 3), dtype=np.uint8))
                images.append({"id": index, "file_name": name, "width": 100, "height": 80})
            (source / "annotations.json").write_text(json.dumps({
                "images": images,
                "annotations": [
                    {"id": i, "image_id": i, "category_id": 0, "bbox": [10, 10, 20, 20], "area": 400, "iscrowd": 0}
                    for i in range(3)
                ],
                "categories": [{"id": 0, "name": "cat"}],
            }))
            stats = prepare_dataset(PrepareDatasetConfig(source_path=source, output_root=Path(tmp) / "out"))
            self.assertEqual((stats.source_format, stats.total_images, stats.total_annotations), ("coco", 3, 3))

            # A stray annotations.json never turns a YOLO dataset into a mixed one.
            (source / "labels").mkdir()
            self.assertEqual(detect_dataset_format(source), "yolo")


if __name__ == "__main__":
    unittest.main()
