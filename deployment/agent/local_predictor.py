import hashlib
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image
from torchvision import transforms

from deployment.shared.config import FL_SRC_DIR, PROJECT_ROOT

if str(FL_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(FL_SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_healthcare.src.model import ChestCNN
from federated_healthcare.src.checkpoint_manager import load_raw_state_dict


CLASS_NAMES = {0: "NORMAL", 1: "PNEUMONIA"}


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class LocalHospitalPredictor:
    """
    Executes chest X-ray inference strictly on the local hospital laptop.
    Images and pixels never leave this machine.
    """

    def __init__(self, models_cache_dir: Path, history_file: Path):
        self.models_cache_dir = Path(models_cache_dir)
        self.models_cache_dir.mkdir(parents=True, exist_ok=True)
        self.history_file = Path(history_file)
        self.transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ])
        self._loaded_model: Optional[ChestCNN] = None
        self._loaded_version: Optional[str] = None

    def verify_and_load_model(self, model_path: Path, expected_sha256: str, model_version: str) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        actual_hash = compute_sha256(model_path)
        if actual_hash != expected_sha256:
            raise ValueError(
                f"Checksum mismatch for {model_version}: expected {expected_sha256}, got {actual_hash}"
            )
        state_dict, _ = load_raw_state_dict(model_path, map_location="cpu")
        model = ChestCNN()
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        self._loaded_model = model
        self._loaded_version = model_version

    def predict_image(self, image_path: Path) -> Dict[str, Any]:
        if self._loaded_model is None or not self._loaded_version:
            raise RuntimeError("No approved model is currently loaded locally.")

        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        try:
            with Image.open(image_path) as img:
                img = img.convert("L")
                tensor = self.transform(img).unsqueeze(0)
        except Exception as exc:
            raise ValueError(f"Unsupported or corrupted image file: {exc}")

        with torch.no_grad():
            logits = self._loaded_model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            conf_normal = float(probs[0].item())
            conf_pneumonia = float(probs[1].item())
            pred_idx = int(torch.argmax(probs).item())

        record = {
            "prediction_id": uuid.uuid4().hex[:12],
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "model_version": self._loaded_version,
            "predicted_class": CLASS_NAMES[pred_idx],
            "confidence_normal": round(conf_normal, 4),
            "confidence_pneumonia": round(conf_pneumonia, 4),
            "disclaimer": "AI prediction only — not a clinical medical diagnosis.",
        }
        self._append_history(record)
        return record

    def _append_history(self, record: Dict[str, Any]) -> None:
        history = self.get_history()
        history.insert(0, record)
        history = history[:200]
        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.history_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    def get_history(self) -> List[Dict[str, Any]]:
        if not self.history_file.is_file():
            return []
        try:
            with open(self.history_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def clear_history(self) -> None:
        if self.history_file.is_file():
            self.history_file.unlink()
