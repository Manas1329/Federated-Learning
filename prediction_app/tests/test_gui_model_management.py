import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox

from prediction_app.config import load_config
from prediction_app.gui import DEFAULT_MODEL_FILENAMES, PredictionWindow


class ModelManagementGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.model_directory = self.root / "models"
        self.received_directory = self.model_directory / "received"
        self.model_directory.mkdir(parents=True)
        self.received_directory.mkdir()

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_default_discovery_import_removal_and_default_confirmation(self):
        checkpoint_source = (
            Path(__file__).resolve().parents[2]
            / "federated_healthcare"
            / "models"
            / "global_model_a_pure.pth"
        )
        self.assertTrue(
            checkpoint_source.is_file(),
            "The repository checkpoint used for this GUI test must be present.",
        )
        for filename in DEFAULT_MODEL_FILENAMES:
            shutil.copyfile(checkpoint_source, self.model_directory / filename)

        config_path = self.root / "config.json"
        config, _ = load_config(config_path)
        config["model_directory"] = str(self.model_directory)
        config["received_directory"] = str(self.received_directory)
        config["receiver_port"] = 0

        with patch("prediction_app.gui.load_config", return_value=(config, config_path)):
            window = PredictionWindow()
        try:
            self.assertEqual(window.model_combo.count(), 3)
            self.assertEqual(
                {window.model_combo.itemText(i) for i in range(3)},
                DEFAULT_MODEL_FILENAMES,
            )

            external_model = self.root / "external_model.pth"
            shutil.copyfile(checkpoint_source, external_model)
            with patch(
                "prediction_app.gui.QFileDialog.getOpenFileName",
                return_value=(str(external_model), ""),
            ):
                window.add_model()
            imported_model = self.model_directory / external_model.name
            self.assertTrue(imported_model.is_file())
            self.assertEqual(window.model_combo.count(), 4)

            received_model = self.received_directory / "received_global.pth"
            shutil.copyfile(checkpoint_source, received_model)
            window.receiver_event.emit({
                "event": "received",
                "filename": received_model.name,
                "path": str(received_model),
            })
            self.application.processEvents()
            self.assertEqual(window.model_combo.count(), 5)
            self.assertGreaterEqual(
                window.model_combo.findText(received_model.name),
                0,
            )

            window.model_combo.setCurrentIndex(
                window.model_combo.findText(external_model.name)
            )
            with patch(
                "prediction_app.gui.QMessageBox.question",
                return_value=QMessageBox.StandardButton.Yes,
            ):
                window.remove_model()
            self.assertFalse(imported_model.exists())
            self.assertEqual(window.model_combo.count(), 4)

            default_model = self.model_directory / "global_model_a_pure.pth"
            window.model_combo.setCurrentIndex(
                window.model_combo.findText(default_model.name)
            )
            with patch(
                "prediction_app.gui.QMessageBox.question",
                return_value=QMessageBox.StandardButton.No,
            ):
                window.remove_model()
            self.assertTrue(default_model.exists())
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
