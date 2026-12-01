"""Core logic tests for the mixed-breed benchmark; no model downloads."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from mixed_breed_benchmark.data import (  # noqa: E402
    match_parent_label,
    normalize_label,
    write_results,
)
from mixed_breed_benchmark.extra_controls import parse_breed_output  # noqa: E402
from mixed_breed_benchmark.metrics import (  # noqa: E402
    residual_ranking,
    score_group_rankings,
    score_rankings,
    selective_metrics,
)


class MixedBreedBenchmarkTests(unittest.TestCase):
    def test_label_matching_handles_exact_alias_and_unmatched_values(self):
        names = {1: "Siberian husky", 2: "Eskimo dog", 3: "Golden retriever"}
        aliases = {"husky": ["siberian husky", "eskimo dog"]}
        self.assertEqual(normalize_label("Golden-Retriever"), "golden retriever")
        self.assertEqual(match_parent_label("Golden Retriever", names, aliases), {3})
        self.assertEqual(match_parent_label("husky", names, aliases), {1, 2})
        self.assertEqual(match_parent_label("unknown", names, aliases), set())

    def test_top_k_metrics_use_parent_alias_sets(self):
        rankings = [[1, 3, 4], [2, 5, 6]]
        parents = [({1, 2}, {3}), ({1, 2}, {7})]
        metrics, details = score_rankings(rankings, parents)
        self.assertEqual(metrics["both_top2"], 0.5)
        self.assertEqual(metrics["one_top2"], 1.0)
        self.assertEqual(metrics["both_top3"], 0.5)
        self.assertEqual(details[0]["both_top2"], 1)
        self.assertEqual(details[1]["one_top3"], 1)

    def test_metric_alignment_and_short_rankings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "same non-zero"):
            score_rankings([[1, 2, 3]], [])
        with self.assertRaisesRegex(ValueError, "at least three"):
            score_rankings([[1, 2]], [({1}, {2})])

    def test_residual_ranking_masks_the_original_top1(self):
        image = np.array([1.0, 0.4, 0.1])
        texts = np.eye(3)
        ranking = residual_ranking(image, texts, 0.5)
        self.assertEqual(ranking[0], 0)
        self.assertEqual(len(set(ranking)), 3)
        self.assertEqual(ranking[1:], [1, 2])

    def test_group_scoring_can_require_two_same_group_predictions(self):
        groups = {"a": "group1", "b": "group1", "c": "group2"}
        predicted = [["a", "c", "b"]]
        parents = [("a", "b")]
        loose = score_group_rankings(predicted, parents, groups, strict_same_group=False)
        strict = score_group_rankings(predicted, parents, groups, strict_same_group=True)
        self.assertEqual(loose["both_top2"], 1.0)
        self.assertEqual(strict["both_top2"], 0.0)
        self.assertEqual(strict["both_top3"], 1.0)

    def test_selective_metrics_keep_lowest_entropy_rows(self):
        rows = [
            {"both_top2": 0, "one_top2": 1, "both_top3": 0, "one_top3": 1},
            {"both_top2": 1, "one_top2": 1, "both_top3": 1, "one_top3": 1},
        ]
        output = selective_metrics([0.9, 0.1], rows, [0.5, 1.0])
        self.assertEqual(output[0]["both_top2"], 1.0)
        self.assertEqual(output[1]["both_top2"], 0.5)

    def test_qwen_parser_preserves_output_order_and_removes_duplicates(self):
        parsed = parse_breed_output(
            "beagle, pug, beagle, golden retriever",
            ["golden retriever", "beagle", "pug"],
            [10, 11, 12],
        )
        self.assertEqual(parsed, [11, 12, 10])

    def test_result_writer_creates_repository_standard_files(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            write_results(
                output,
                {
                    "sample_count": 1,
                    "methods": {"demo": {"both_top2": 1.0}},
                    "effective_settings": {"mode": "smoke"},
                },
                [{"filename": "one.jpg", "top1": "beagle"}],
                {
                    "run_id": "test-run",
                    "mode": "smoke",
                    "commit": "abc",
                    "command": "test",
                    "config_path": "config.json",
                    "dataset_source": "example@1",
                    "device": "cpu",
                    "hardware": "CPU",
                    "experiment": "imagenet",
                    "seed": 100,
                    "dependencies": {"numpy": "test"},
                    "source_identifiers": {"revision": "test"},
                },
            )
            self.assertEqual(
                {path.name for path in output.iterdir()},
                {"metrics.json", "predictions.csv", "run.md"},
            )
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["run"]["commit"], "abc")


if __name__ == "__main__":
    unittest.main()
