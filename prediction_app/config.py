"""Configuration and filesystem paths for the prediction application."""

import json
import secrets
from pathlib import Path
from typing import Any


APP_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = APP_DIR / "config.json"


def _default_config() -> dict[str, Any]:
    return {
        "model_directory": "models",
        "received_directory": "models/received",
        "receiver_host": "0.0.0.0",
        "receiver_port": 8765,
        "hospital_ips": [],
        "transfer_secret": secrets.token_urlsafe(32),
        "device_preference": "auto",
        "tls": {
            "enabled": False,
            "certificate": "",
            "private_key": "",
            "ca_certificate": "",
        },
        "sender_retries": 3,
        "sender_retry_delay_seconds": 2,
    }


def load_config(path: Path | None = None) -> tuple[dict[str, Any], Path]:
    """Load configuration, creating a private random transfer secret on first use."""
    config_path = Path(path or DEFAULT_CONFIG_PATH).resolve()
    created_config = not config_path.exists()
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as config_file:
            config = json.load(config_file)
        if not isinstance(config, dict):
            raise ValueError(f"Configuration must be a JSON object: {config_path}")
    else:
        config = _default_config()

    defaults = _default_config()
    had_secret = "transfer_secret" in config
    for key, value in defaults.items():
        config.setdefault(key, value)
    if not isinstance(config.get("tls"), dict):
        raise ValueError("The 'tls' configuration entry must be an object.")
    for key, value in defaults["tls"].items():
        config["tls"].setdefault(key, value)

    if not isinstance(config["transfer_secret"], str):
        raise ValueError("'transfer_secret' must be a string.")
    if not had_secret or not config["transfer_secret"]:
        config["transfer_secret"] = secrets.token_urlsafe(32)
        save_config(config, config_path)
    elif created_config:
        save_config(config, config_path)

    port = config["receiver_port"]
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise ValueError("'receiver_port' must be an integer from 0 to 65535.")
    if not isinstance(config["device_preference"], str) or config[
        "device_preference"
    ] not in {"auto", "cpu", "cuda"}:
        raise ValueError("'device_preference' must be 'auto', 'cpu', or 'cuda'.")
    if not isinstance(config["receiver_host"], str) or not config["receiver_host"]:
        raise ValueError("'receiver_host' must be a non-empty hostname or IP address.")
    if not all(
        isinstance(config[key], str) and config[key]
        for key in ("model_directory", "received_directory")
    ):
        raise ValueError("Model and received directories must be non-empty paths.")
    if not isinstance(config["tls"].get("enabled"), bool):
        raise ValueError("'tls.enabled' must be a boolean.")
    if not all(
        isinstance(config["tls"].get(key), str)
        for key in ("certificate", "private_key", "ca_certificate")
    ):
        raise ValueError("TLS certificate settings must be strings.")
    if not isinstance(config["hospital_ips"], list) or not all(
        isinstance(address, str) and address.strip()
        for address in config["hospital_ips"]
    ):
        raise ValueError("'hospital_ips' must be a list of non-empty IP addresses.")
    return config, config_path


def save_config(config: dict[str, Any], path: Path) -> None:
    """Persist configuration atomically with owner-only permissions where supported."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as config_file:
        json.dump(config, config_file, indent=2)
        config_file.write("\n")
    temporary_path.replace(path)


def configured_path(config: dict[str, Any], config_path: Path, key: str) -> Path:
    """Resolve a configured directory relative to the configuration file."""
    raw_path = Path(config[key]).expanduser()
    if not raw_path.is_absolute():
        raw_path = config_path.parent / raw_path
    return raw_path.resolve()
