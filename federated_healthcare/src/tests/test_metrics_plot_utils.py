import sys
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from metrics_plot_utils import latest_run_metrics, read_jagged_csv
import paths as paths_module


class TestLatestRunMetrics(unittest.TestCase):
    def test_selects_final_run_after_round_counter_restarts(self):
        metrics = pd.DataFrame(
            {
                "Round": [1, 2, 1, 2, 3],
                "Accuracy": [0.7, 0.8, 0.6, 0.9, 0.95],
            }
        )

        latest = latest_run_metrics(metrics)

        self.assertEqual(latest["Round"].tolist(), [1, 2, 3])
        self.assertEqual(latest["Accuracy"].tolist(), [0.6, 0.9, 0.95])

    def test_orders_rounds_in_latest_run(self):
        metrics = pd.DataFrame(
            {
                "Round": [1, 2, 1, 4, 3],
                "Loss": [0.8, 0.6, 0.9, 0.4, 0.5],
            }
        )

        latest = latest_run_metrics(metrics)

        self.assertEqual(latest["Round"].tolist(), [1, 3, 4])
        self.assertEqual(latest["Loss"].tolist(), [0.9, 0.5, 0.4])

    def test_preserves_single_run_including_baseline_round(self):
        metrics = pd.DataFrame(
            {
                "Round": [0, 1, 2],
                "Loss": [0.7, 0.5, 0.3],
            }
        )

        latest = latest_run_metrics(metrics)

        pd.testing.assert_frame_equal(latest, metrics)

    def test_reads_mixed_width_rows_without_dropping_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "mixed.csv"
            csv_path.write_text(
                "a,b,c\n1,,3\n4,5\n6,7,8,9\n",
                encoding="utf-8",
            )

            frame = read_jagged_csv(csv_path)

        self.assertEqual(len(frame), 3)
        self.assertTrue(pd.isna(frame.iloc[0, 1]))
        self.assertTrue(pd.isna(frame.iloc[1, 2]))
        self.assertEqual(frame.iloc[2, 3], "9")

    def test_resolves_active_run_from_nested_runs_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            results_dir = Path(temp_dir) / "results"
            run_dir = results_dir / "runs" / "active-run"
            run_dir.mkdir(parents=True)
            pointer_dir = results_dir / "active_runs"
            pointer_dir.mkdir()
            (pointer_dir / "a_pure.json").write_text(
                json.dumps({"run_id": "active-run"}),
                encoding="utf-8",
            )

            with patch.object(paths_module, "RESULTS_DIR", results_dir), patch.object(
                paths_module, "RUNS_RESULTS_DIR", results_dir
            ):
                resolved = paths_module.resolve_run_results_dir("a_pure")

        self.assertEqual(resolved, run_dir)


if __name__ == "__main__":
    unittest.main()
