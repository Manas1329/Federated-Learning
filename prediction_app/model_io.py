"""Strict checkpoint loading, filesystem discovery, and local prediction."""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_healthcare.src.model import ChestCNN


CLASSES = ("NORMAL", "PNEUMONIA")
IMAGE_SIZE = (128, 128)
SUPPORTED_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
EVALUATION_TRANSFORM = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
])


@dataclass(frozen=True)
class Prediction:
    predicted_class: str
    normal_probability: float
    pneumonia_probability: float


def resolve_device(preference: str) -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if preference != "auto":
        raise ValueError(f"Unsupported device preference: {preference}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _read_checkpoint(path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    try:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Could not read checkpoint '{path.name}': {exc}") from exc

    if not isinstance(loaded, dict):
        raise ValueError("Checkpoint must contain a state-dict mapping.")
    if "state_dict" in loaded:
        state_dict = loaded["state_dict"]
        metadata = loaded.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Checkpoint metadata must be a mapping.")
    else:
        state_dict = loaded
        metadata = {}
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("Checkpoint does not contain model weights.")
    if not all(isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise ValueError("Checkpoint weights must all be tensors.")
    return state_dict, metadata


def load_model(
    checkpoint_path: Path,
    device_preference: str = "auto",
    require_pth_extension: bool = True,
) -> tuple[ChestCNN, dict[str, Any]]:
    """Load only a compatible, trained ChestCNN checkpoint; never use random weights."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model file does not exist: {checkpoint_path}")
    if require_pth_extension and checkpoint_path.suffix.lower() != ".pth":
        raise ValueError("Model files must use the .pth extension.")

    state_dict, metadata = _read_checkpoint(checkpoint_path)
    model = ChestCNN()
    try:
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(
            f"'{checkpoint_path.name}' is incompatible with the repository's "
            f"ChestCNN architecture: {exc}"
        ) from exc

    device = resolve_device(device_preference)
    model.to(device)
    model.eval()
    with torch.inference_mode():
        output = model(torch.zeros((1, 1, *IMAGE_SIZE), device=device))
    if output.shape != (1, len(CLASSES)):
        raise ValueError(
            f"Model returned output shape {tuple(output.shape)}; expected (1, 2)."
        )
    return model, metadata


def discover_models(
    model_directory: Path,
    received_directory: Path,
    device_preference: str = "auto",
) -> tuple[list[Path], list[str]]:
    """Discover and validate .pth files in both configured model folders."""
    candidates: set[Path] = set()
    for directory in (Path(model_directory), Path(received_directory)):
        if directory.is_dir():
            candidates.update(
                path.resolve()
                for path in directory.iterdir()
                if path.is_file() and path.suffix.lower() == ".pth"
            )
    valid: list[Path] = []
    errors: list[str] = []
    for path in sorted(candidates, key=lambda item: (item.name.casefold(), str(item))):
        try:
            load_model(path, device_preference)
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")
        else:
            valid.append(path)
    return valid, errors


def validate_image_path(image_path: Path) -> None:
    if not Path(image_path).is_file():
        raise FileNotFoundError(f"X-ray image does not exist: {image_path}")
    if Path(image_path).suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(
            "Unsupported image format. Select a BMP, JPEG, PNG, or TIFF image."
        )


def predict(
    checkpoint_path: Path,
    image_path: Path,
    device_preference: str = "auto",
) -> Prediction:
    validate_image_path(image_path)
    model, _ = load_model(checkpoint_path, device_preference)
    try:
        with Image.open(image_path) as source:
            image = source.convert("L")
            transformed = EVALUATION_TRANSFORM(image)
            if not isinstance(transformed, torch.Tensor):
                raise RuntimeError("Evaluation preprocessing did not produce a tensor.")
            tensor = transformed.unsqueeze(0)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Could not decode image '{Path(image_path).name}': {exc}") from exc

    device = next(model.parameters()).device
    with torch.inference_mode():
        logits = model(tensor.to(device))
        if logits.shape != (1, len(CLASSES)):
            raise ValueError(
                f"Model returned output shape {tuple(logits.shape)}; expected (1, 2)."
            )
        probabilities = torch.softmax(logits, dim=1)[0].cpu()
    normal_probability = float(probabilities[0])
    pneumonia_probability = float(probabilities[1])
    predicted_class = CLASSES[int(torch.argmax(probabilities).item())]
    return Prediction(
        predicted_class=predicted_class,
        normal_probability=normal_probability,
        pneumonia_probability=pneumonia_probability,
    )


def transfer_metadata(checkpoint_path: Path) -> dict[str, Any]:
    """Expose only non-sensitive model provenance in transfer headers."""
    _, metadata = _read_checkpoint(Path(checkpoint_path))
    allowed_keys = (
        "run_id",
        "training_mode",
        "final_round",
        "best_round",
        "checkpoint_role",
        "model_hash",
    )
    return {
        key: metadata[key]
        for key in allowed_keys
        if isinstance(metadata.get(key), (str, int, float, bool))
    }
