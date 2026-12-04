import unittest
from unittest.mock import patch

from webapp.core.metrics_reader import MetricsReader


class MetricsReaderUnavailableResultsTests(unittest.TestCase):
    def setUp(self):
        self.reader = MetricsReader()

    def test_global_curve_reports_a_missing_active_run_without_fake_metrics(self):
        with patch.object(
            self.reader,
            "read_global_metrics",
            side_effect=FileNotFoundError("missing run directory"),
        ):
            result = self.reader.get_training_curve_data("a_pure")

        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["rounds"], [])
        self.assertEqual(result["accuracies"], [])
        self.assertIsNone(result["latest"])

    def test_hospital_curve_reports_a_missing_active_run_without_fake_metrics(self):
        with patch.object(
            self.reader,
            "read_client_metrics",
            side_effect=FileNotFoundError("missing run directory"),
        ):
            result = self.reader.get_hospital_training_curve("HOSPITAL-1", "a_pure")

        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["hospital_code"], "HOSPITAL-1")
        self.assertEqual(result["rounds"], [])
        self.assertEqual(result["accuracies"], [])

    def test_empty_global_curve_does_not_report_zero_as_a_recorded_latest_metric(self):
        with (
            patch.object(self.reader, "read_global_metrics", return_value=[]),
            patch.object(self.reader, "read_round_info", return_value=[]),
        ):
            result = self.reader.get_training_curve_data("a_pure")

        self.assertIsNone(result["latest"])


if __name__ == "__main__":
    unittest.main()
