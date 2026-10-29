"""Small data-boundary and evidence-alignment checks; no pretrained downloads."""

import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / "src/run_backbone_ablation.py"
SPEC = importlib.util.spec_from_file_location("backbone_ablation", MODULE_PATH)
ablation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ablation)


class FixedClassifier:
    classes_ = np.array(["a", "b", "c", "d"])

    def decision_function(self, x):
        return np.asarray(x)

    def predict(self, x):
        return self.classes_[np.argmax(x, axis=1)]


class AblationEvidenceTests(unittest.TestCase):
    def test_four_retriever_filter_precedes_all_image_io(self):
        rows, classes, _ = ablation.load_manifest("four_retrievers")
        self.assertEqual(len(rows), 320)
        self.assertEqual(len(classes), 4)
        self.assertEqual({row["split"] for row in rows}, {"train", "val"})
        self.assertEqual(sum(row["split"] == "train" for row in rows), 256)
        self.assertTrue(all(row["path"].startswith("train/") for row in rows))
        # This succeeds even when no image root or test files exist: loading the
        # manifest must not touch image bytes or test-file metadata.

    def test_ten_breed_retains_committed_test_partition(self):
        rows, classes, _ = ablation.load_manifest("ten_breed")
        self.assertEqual(len(rows), 1724)
        self.assertEqual(len(classes), 10)
        self.assertEqual(sum(row["split"] == "test" for row in rows), 259)

    def test_changed_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "changed.csv"
            original = ablation.STUDIES["four_retrievers"]["manifest"].read_bytes()
            path.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "Manifest checksum"):
                ablation.load_manifest("four_retrievers", path)

    def test_verification_rejects_changed_input_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "train.dat"
            path.write_bytes(b"changed")
            rows = [{"path": "train.dat", "breed": "a", "split": "train",
                     "expected_sha256": hashlib.sha256(b"original").hexdigest()}]
            with self.assertRaisesRegex(ValueError, "Image checksum mismatch"):
                ablation.verify_inputs(rows, root)

    def test_prediction_scores_keep_sample_order_and_top3(self):
        rows = [{"path": "second.jpg", "breed": "c", "split": "val"},
                {"path": "first.jpg", "breed": "a", "split": "val"}]
        scores = np.array([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]])
        metrics, predictions, matrix, classes = ablation.evaluate(FixedClassifier(), scores, rows)
        self.assertEqual([row["path"] for row in predictions], ["second.jpg", "first.jpg"])
        self.assertEqual([row["predicted"] for row in predictions], ["d", "a"])
        self.assertEqual(predictions[0]["score:c"], 2.0)
        self.assertEqual(predictions[0]["top2"], "c")
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["top3_accuracy"], 1.0)
        self.assertEqual(int(matrix.sum()), 2)
        self.assertEqual(classes, ["a", "b", "c", "d"])

    def test_alignment_mismatch_fails_before_prediction(self):
        with self.assertRaisesRegex(ValueError, "Prediction rows"):
            ablation.evaluate(FixedClassifier(), np.ones((2, 4)), [])

    def test_duplicate_bytes_require_explicit_audit_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = []
            for name, split in (("first.jpg", "val"), ("second.jpg", "test")):
                (root / name).write_bytes(b"same bytes")
                rows.append({"path": name, "breed": "a", "split": split,
                             "expected_sha256": None})
            with self.assertRaisesRegex(ValueError, "Duplicate image bytes"):
                ablation.verify_inputs(rows, root)
            verified = ablation.verify_inputs(rows, root, allow_duplicates=True)
            self.assertEqual(len(ablation.duplicate_groups(verified)), 1)
            self.assertEqual(len(verified), 2)

    def test_test_sensitivity_excludes_training_and_validation_hashes(self):
        rows = [
            {"split": "train", "sha256": "a"},
            {"split": "val", "sha256": "b"},
            {"split": "test", "sha256": "b"},
            {"split": "test", "sha256": "c"},
            {"split": "test", "sha256": "a"},
        ]
        self.assertEqual(ablation.test_without_fit_duplicates(rows).tolist(),
                         [False, False, False, True, False])


if __name__ == "__main__":
    unittest.main()
