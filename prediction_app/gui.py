"""PySide6 desktop interface for local chest X-ray research predictions."""

import shutil
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from prediction_app.config import configured_path, load_config
from prediction_app.model_io import (
    Prediction,
    SUPPORTED_IMAGE_SUFFIXES,
    discover_models,
    load_model,
    predict,
)
from prediction_app.receiver import ModelReceiver


DEFAULT_MODEL_FILENAMES = {
    "global_model_a_pure.pth",
    "global_model_b_quantized.pth",
    "global_model_c_dp.pth",
}


class PredictionWorker(QThread):
    prediction_ready = Signal(object)
    prediction_failed = Signal(str)

    def __init__(
        self,
        model_path: Path,
        image_path: Path,
        device_preference: str,
    ) -> None:
        super().__init__()
        self.model_path = model_path
        self.image_path = image_path
        self.device_preference = device_preference

    def run(self) -> None:
        try:
            result = predict(
                self.model_path,
                self.image_path,
                self.device_preference,
            )
        except Exception as exc:
            self.prediction_failed.emit(str(exc))
        else:
            self.prediction_ready.emit(result)


class PredictionWindow(QMainWindow):
    receiver_event = Signal(dict)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Federated Learning - Local X-ray Prediction")
        self.resize(820, 720)

        self.config, self.config_path = load_config()
        self.model_directory = configured_path(
            self.config, self.config_path, "model_directory"
        )
        self.received_directory = configured_path(
            self.config, self.config_path, "received_directory"
        )
        self.model_directory.mkdir(parents=True, exist_ok=True)
        self.received_directory.mkdir(parents=True, exist_ok=True)
        self.image_path: Path | None = None
        self.active_model_path: Path | None = None
        self.worker: PredictionWorker | None = None
        self.receiver_start_error: str | None = None

        self._build_ui()
        self.receiver_event.connect(self._handle_receiver_event)
        self._start_receiver()
        self.refresh_models()
        if self.receiver_start_error:
            self.status_label.setText(
                f"Model receiver could not start: {self.receiver_start_error}. "
                "Local models remain available."
            )
        elif self.receiver is not None:
            self.status_label.setText(
                f"Receiver listening on "
                f"{self.config['receiver_host']}:{self.receiver.bound_port}."
            )

    def _build_ui(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)

        model_group = QGroupBox("Available models")
        model_layout = QVBoxLayout(model_group)
        selection_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._selection_changed)
        selection_row.addWidget(self.model_combo, 1)
        model_layout.addLayout(selection_row)

        model_buttons = QHBoxLayout()
        self.add_model_button = QPushButton("Add Model")
        self.add_model_button.clicked.connect(self.add_model)
        self.remove_model_button = QPushButton("Remove Model")
        self.remove_model_button.clicked.connect(self.remove_model)
        self.refresh_button = QPushButton("Refresh Models")
        self.refresh_button.clicked.connect(self.refresh_models)
        model_buttons.addWidget(self.add_model_button)
        model_buttons.addWidget(self.remove_model_button)
        model_buttons.addWidget(self.refresh_button)
        model_layout.addLayout(model_buttons)

        self.selected_model_label = QLabel("Selected model: none")
        self.model_info_label = QLabel("Model information: -")
        self.model_info_label.setWordWrap(True)
        model_layout.addWidget(self.selected_model_label)
        model_layout.addWidget(self.model_info_label)
        layout.addWidget(model_group)

        image_group = QGroupBox("X-ray image")
        image_layout = QVBoxLayout(image_group)
        image_buttons = QHBoxLayout()
        self.select_image_button = QPushButton("Select X-ray Image")
        self.select_image_button.clicked.connect(self.select_image)
        image_buttons.addWidget(self.select_image_button)
        self.image_name_label = QLabel("No image selected")
        image_buttons.addWidget(self.image_name_label, 1)
        image_layout.addLayout(image_buttons)
        self.image_preview = QLabel("Image preview")
        self.image_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_preview.setMinimumSize(320, 260)
        self.image_preview.setStyleSheet(
            "QLabel { background: #f1f3f5; border: 1px solid #cbd2d9; }"
        )
        image_layout.addWidget(self.image_preview, 1)
        layout.addWidget(image_group, 1)

        action_row = QHBoxLayout()
        self.predict_button = QPushButton("Predict")
        self.predict_button.clicked.connect(self.start_prediction)
        self.clear_button = QPushButton("Clear / Reset")
        self.clear_button.clicked.connect(self.clear_results)
        action_row.addWidget(self.predict_button)
        action_row.addWidget(self.clear_button)
        layout.addLayout(action_row)

        result_group = QGroupBox("Research prediction - not a clinical diagnosis")
        result_layout = QVBoxLayout(result_group)
        self.predicted_label = QLabel("Predicted class: -")
        self.normal_probability_label = QLabel("NORMAL probability: -")
        self.pneumonia_probability_label = QLabel("PNEUMONIA probability: -")
        for label in (
            self.predicted_label,
            self.normal_probability_label,
            self.pneumonia_probability_label,
        ):
            result_layout.addWidget(label)
        layout.addWidget(result_group)

        self.transfer_progress = QProgressBar()
        self.transfer_progress.setRange(0, 100)
        self.transfer_progress.setValue(0)
        self.transfer_progress.setFormat("Model transfer: idle")
        layout.addWidget(self.transfer_progress)
        self.status_label = QLabel("Starting application...")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.setCentralWidget(central)

    def _start_receiver(self) -> None:
        tls_config = dict(self.config["tls"])
        for key in ("certificate", "private_key"):
            raw_path = tls_config.get(key, "")
            if raw_path:
                tls_path = Path(raw_path).expanduser()
                if not tls_path.is_absolute():
                    tls_path = self.config_path.parent / tls_path
                tls_config[key] = str(tls_path.resolve())
        try:
            self.receiver = ModelReceiver(
                host=self.config["receiver_host"],
                port=self.config["receiver_port"],
                secret=self.config["transfer_secret"],
                received_directory=self.received_directory,
                device_preference=self.config["device_preference"],
                progress_callback=self.receiver_event.emit,
                tls_config=tls_config,
            )
            self.receiver.start()
        except (OSError, ValueError, RuntimeError) as exc:
            self.receiver = None
            self.receiver_start_error = str(exc)

    def _model_paths(self) -> list[Path]:
        return [
            Path(self.model_combo.itemData(index)).resolve()
            for index in range(self.model_combo.count())
            if self.model_combo.itemData(index)
        ]

    def refresh_models(self, show_errors: bool = True) -> None:
        previous_selection = self.model_combo.currentData()
        models, errors = discover_models(
            self.model_directory,
            self.received_directory,
            self.config["device_preference"],
        )
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for path in models:
            self.model_combo.addItem(path.name, str(path))
        if previous_selection:
            index = self.model_combo.findData(previous_selection)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
        self.model_combo.blockSignals(False)
        self._selection_changed()

        if errors and show_errors:
            details = "\n".join(errors[:8])
            if len(errors) > 8:
                details += f"\n...and {len(errors) - 8} more."
            QMessageBox.warning(
                self,
                "Some models were not loaded",
                "Incompatible or invalid .pth files were excluded:\n\n" + details,
            )
        if not errors:
            self.status_label.setText(f"{len(models)} compatible model(s) available.")
        elif not show_errors:
            self.status_label.setText(
                f"{len(models)} compatible model(s); {len(errors)} file(s) rejected."
            )

    def _selection_changed(self, _index: int = -1) -> None:
        if _index >= self.model_combo.count():
            return
        raw_path = self.model_combo.currentData()
        self.remove_model_button.setEnabled(
            bool(raw_path) and self.active_model_path is None
        )
        if not raw_path:
            self.selected_model_label.setText("Selected model: none")
            self.model_info_label.setText("Model information: -")
            return

        path = Path(raw_path)
        self.selected_model_label.setText(f"Selected model: {path.name}")
        try:
            _, metadata = load_model(path, self.config["device_preference"])
        except (OSError, RuntimeError, ValueError) as exc:
            self.model_info_label.setText(f"Model information: unavailable ({exc})")
            return
        information = {
            key: metadata[key]
            for key in (
                "run_id",
                "training_mode",
                "final_round",
                "best_round",
                "checkpoint_role",
            )
            if key in metadata
        }
        details = ", ".join(f"{key}: {value}" for key, value in information.items())
        self.model_info_label.setText(
            f"Model information: {details or 'ChestCNN binary classifier; checkpoint validated.'}"
        )

    def add_model(self) -> None:
        source_name, _ = QFileDialog.getOpenFileName(
            self,
            "Add PyTorch model",
            str(Path.home()),
            "PyTorch models (*.pth)",
        )
        if not source_name:
            return
        source = Path(source_name).resolve()
        if source.suffix.lower() != ".pth":
            QMessageBox.warning(self, "Unsupported model", "Select a .pth file.")
            return
        try:
            load_model(source, self.config["device_preference"])
            if source not in self._model_paths():
                destination = self._unique_import_path(source.name)
                shutil.copy2(source, destination)
                load_model(destination, self.config["device_preference"])
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.critical(
                self,
                "Model import failed",
                f"The model was not imported:\n{exc}",
            )
            return
        self.refresh_models(show_errors=False)
        self.status_label.setText(f"Model imported: {source.name}")

    def _unique_import_path(self, filename: str) -> Path:
        destination = self.model_directory / filename
        if not destination.exists():
            return destination
        for index in range(1, 10000):
            candidate = destination.with_name(
                f"{destination.stem}_imported_{index}{destination.suffix}"
            )
            if not candidate.exists():
                return candidate
        raise FileExistsError("Could not create a unique filename for the imported model.")

    def remove_model(self) -> None:
        raw_path = self.model_combo.currentData()
        if not raw_path:
            return
        model_path = Path(raw_path).resolve()
        if self.active_model_path == model_path:
            QMessageBox.warning(
                self,
                "Prediction in progress",
                "The selected model cannot be removed during an active prediction.",
            )
            return
        is_default = model_path.name in DEFAULT_MODEL_FILENAMES
        prompt = (
            f"Remove default model '{model_path.name}' from disk?"
            if is_default
            else f"Remove '{model_path.name}' from disk?"
        )
        answer = QMessageBox.question(
            self,
            "Confirm model removal",
            prompt,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            model_path.unlink()
        except OSError as exc:
            QMessageBox.critical(
                self,
                "Model removal failed",
                f"Could not remove the model:\n{exc}",
            )
            return
        self.refresh_models(show_errors=False)
        self.status_label.setText(f"Removed model: {model_path.name}")

    def select_image(self) -> None:
        image_name, _ = QFileDialog.getOpenFileName(
            self,
            "Select chest X-ray image",
            str(Path.home()),
            "Images (*.bmp *.jpeg *.jpg *.png *.tif *.tiff)",
        )
        if not image_name:
            return
        path = Path(image_name).resolve()
        if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            QMessageBox.warning(
                self,
                "Unsupported image",
                "Select a BMP, JPEG, PNG, or TIFF image.",
            )
            return
        self.image_path = path
        self.image_name_label.setText(path.name)
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            self.image_path = None
            self.image_name_label.setText("No image selected")
            QMessageBox.warning(
                self,
                "Invalid image",
                "The selected file could not be decoded as an image.",
            )
            return
        self.image_preview.setPixmap(
            pixmap.scaled(
                self.image_preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        self._clear_prediction_display()

    def start_prediction(self) -> None:
        raw_path = self.model_combo.currentData()
        if not raw_path:
            QMessageBox.warning(self, "No model selected", "Select a compatible model.")
            return
        if self.image_path is None or not self.image_path.is_file():
            QMessageBox.warning(
                self,
                "No X-ray image selected",
                "Select an existing X-ray image before predicting.",
            )
            return
        self.active_model_path = Path(raw_path).resolve()
        self._set_prediction_controls_enabled(False)
        self.status_label.setText("Running local prediction...")
        self.worker = PredictionWorker(
            self.active_model_path,
            self.image_path,
            self.config["device_preference"],
        )
        self.worker.prediction_ready.connect(self._show_prediction)
        self.worker.prediction_failed.connect(self._show_prediction_error)
        self.worker.finished.connect(self._prediction_finished)
        self.worker.start()

    def _show_prediction(self, result: Prediction) -> None:
        self.predicted_label.setText(
            f"Predicted class: {result.predicted_class}"
        )
        self.normal_probability_label.setText(
            f"NORMAL probability: {result.normal_probability:.2%}"
        )
        self.pneumonia_probability_label.setText(
            f"PNEUMONIA probability: {result.pneumonia_probability:.2%}"
        )
        self.status_label.setText(
            "Research prediction complete. This result is not a clinical diagnosis."
        )

    def _show_prediction_error(self, message: str) -> None:
        self._clear_prediction_display()
        self.status_label.setText(f"Prediction failed: {message}")
        QMessageBox.critical(self, "Prediction failed", message)

    def _prediction_finished(self) -> None:
        self.active_model_path = None
        self._set_prediction_controls_enabled(True)
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.deleteLater()

    def _set_prediction_controls_enabled(self, enabled: bool) -> None:
        self.model_combo.setEnabled(enabled)
        self.add_model_button.setEnabled(enabled)
        self.remove_model_button.setEnabled(enabled and bool(self.model_combo.currentData()))
        self.refresh_button.setEnabled(enabled)
        self.select_image_button.setEnabled(enabled)
        self.predict_button.setEnabled(enabled)
        self.clear_button.setEnabled(enabled)

    def _clear_prediction_display(self) -> None:
        self.predicted_label.setText("Predicted class: -")
        self.normal_probability_label.setText("NORMAL probability: -")
        self.pneumonia_probability_label.setText("PNEUMONIA probability: -")

    def clear_results(self) -> None:
        self.image_path = None
        self.image_name_label.setText("No image selected")
        self.image_preview.clear()
        self.image_preview.setText("Image preview")
        self._clear_prediction_display()
        self.status_label.setText("Image and prediction results cleared.")

    def _handle_receiver_event(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "listening":
            self.status_label.setText(
                f"Receiver listening on {event['host']}:{event['port']}."
            )
        elif kind == "progress":
            total = max(int(event["total"]), 1)
            percentage = int(int(event["received"]) * 100 / total)
            self.transfer_progress.setValue(percentage)
            self.transfer_progress.setFormat(
                f"Receiving {event['filename']}: {percentage}%"
            )
        elif kind == "received":
            self.transfer_progress.setValue(100)
            self.transfer_progress.setFormat(f"Received {event['filename']}")
            self.refresh_models(show_errors=False)
            self.status_label.setText(
                f"Received and validated model: {event['filename']}"
            )
        elif kind == "error":
            self.transfer_progress.setFormat("Model transfer failed")
            self.status_label.setText(str(event.get("message", "Transfer failed.")))

    def closeEvent(self, event) -> None:
        if self.receiver is not None:
            self.receiver.stop()
        if self.worker is not None and self.worker.isRunning():
            self.worker.wait(3000)
        super().closeEvent(event)
