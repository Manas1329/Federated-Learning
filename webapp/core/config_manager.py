import base64
import hashlib
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from cryptography.fernet import Fernet
from sqlalchemy.orm import Session

from .config import settings
from ..models.db_models import ExperimentRun, SystemConfigAudit, SystemConfigEntry


def _get_fernet() -> Fernet:
    raw_key = os.getenv("CONFIG_ENCRYPTION_KEY", "").strip() or settings.SECRET_KEY
    if not raw_key:
        raise RuntimeError("No encryption key available for secure configuration storage.")
    digest = hashlib.sha256(raw_key.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def encrypt_secret(plaintext: str) -> str:
    return _get_fernet().encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_secret(ciphertext: str) -> str:
    return _get_fernet().decrypt(ciphertext.encode("utf-8")).decode("utf-8")


# Explicit allowlist of website-configurable variables
CONFIG_ALLOWLIST: Dict[str, Dict[str, Any]] = {
    "APP_NAME": {
        "category": "General Application Settings",
        "type": "str",
        "default": "Federated Healthcare AI Platform",
        "description": "Display name of the platform.",
        "is_secret": False,
        "lifecycle": "runtime",
        "experiment_locked": False,
    },
    "VERBOSE_LOGGING": {
        "category": "Logging and Monitoring Settings",
        "type": "bool",
        "default": False,
        "description": "Enable verbose Flower/backend logging.",
        "is_secret": False,
        "lifecycle": "server_restart",
        "experiment_locked": False,
    },
    "TRAINING_MODE": {
        "category": "Training Defaults",
        "type": "choice",
        "choices": ["warm_start", "fresh"],
        "default": "warm_start",
        "description": "Default initialization mode for periodic retraining.",
        "is_secret": False,
        "lifecycle": "server_restart",
        "experiment_locked": True,
    },
    "NUM_ROUNDS": {
        "category": "Training Defaults",
        "type": "int",
        "min": 1,
        "max": 200,
        "default": 10,
        "description": "Default number of federated training rounds.",
        "is_secret": False,
        "lifecycle": "server_restart",
        "experiment_locked": True,
    },
    "LOCAL_EPOCHS": {
        "category": "Training Defaults",
        "type": "int",
        "min": 1,
        "max": 50,
        "default": 2,
        "description": "Local training epochs per federated round.",
        "is_secret": False,
        "lifecycle": "agent_restart",
        "experiment_locked": True,
    },
    "BATCH_SIZE": {
        "category": "Training Defaults",
        "type": "int",
        "min": 1,
        "max": 256,
        "default": 32,
        "description": "Local mini-batch size on hospital clients.",
        "is_secret": False,
        "lifecycle": "agent_restart",
        "experiment_locked": True,
    },
    "LEARNING_RATE": {
        "category": "Training Defaults",
        "type": "float",
        "min": 0.00001,
        "max": 1.0,
        "default": 0.001,
        "description": "Adam optimizer learning rate.",
        "is_secret": False,
        "lifecycle": "agent_restart",
        "experiment_locked": True,
    },
    "USE_DP": {
        "category": "Differential Privacy Settings",
        "type": "bool",
        "default": False,
        "description": "Enable Opacus DP-SGD on hospital clients.",
        "is_secret": False,
        "lifecycle": "agent_restart",
        "experiment_locked": True,
    },
    "DP_NOISE_MULTIPLIER": {
        "category": "Differential Privacy Settings",
        "type": "float",
        "min": 0.01,
        "max": 10.0,
        "default": 1.0,
        "description": "Gaussian noise multiplier for DP-SGD.",
        "is_secret": False,
        "lifecycle": "agent_restart",
        "experiment_locked": True,
    },
    "DP_MAX_GRAD_NORM": {
        "category": "Differential Privacy Settings",
        "type": "float",
        "min": 0.1,
        "max": 20.0,
        "default": 1.0,
        "description": "Per-sample gradient clipping norm.",
        "is_secret": False,
        "lifecycle": "agent_restart",
        "experiment_locked": True,
    },
    "USE_QUANTIZATION": {
        "category": "Quantization Settings",
        "type": "bool",
        "default": True,
        "description": "Enable INT8 parameter quantization during upload.",
        "is_secret": False,
        "lifecycle": "server_restart",
        "experiment_locked": True,
    },
    "FL_PORT": {
        "category": "Federated Learning Server Settings",
        "type": "int",
        "min": 1024,
        "max": 65535,
        "default": 8080,
        "description": "Flower gRPC server port.",
        "is_secret": False,
        "lifecycle": "server_restart",
        "experiment_locked": True,
    },
    "TARGET_CLIENTS": {
        "category": "Federated Learning Server Settings",
        "type": "int",
        "min": 1,
        "max": 20,
        "default": 3,
        "description": "Expected number of hospital clients per round.",
        "is_secret": False,
        "lifecycle": "server_restart",
        "experiment_locked": True,
    },
    "HEARTBEAT_INTERVAL_SEC": {
        "category": "Agent Communication Settings",
        "type": "int",
        "min": 5,
        "max": 300,
        "default": 10,
        "description": "Expected hospital agent heartbeat interval (seconds).",
        "is_secret": False,
        "lifecycle": "agent_restart",
        "experiment_locked": False,
    },
    "CORS_ORIGINS": {
        "category": "Network and Tailscale Settings",
        "type": "str",
        "default": "",
        "description": "Comma-separated allowed Tailscale/browser origins.",
        "is_secret": False,
        "lifecycle": "backend_restart",
        "experiment_locked": False,
    },
    "CONFIG_API_WEBHOOK_SECRET": {
        "category": "Security and Authentication Settings",
        "type": "str",
        "default": "",
        "description": "Optional encrypted webhook signing secret.",
        "is_secret": True,
        "lifecycle": "backend_restart",
        "experiment_locked": False,
    },
}


def _validate_value(key: str, raw_val: Any) -> str:
    if key not in CONFIG_ALLOWLIST:
        raise ValueError(f"Unknown or non-configurable variable: {key!r}")
    spec = CONFIG_ALLOWLIST[key]
    vtype = spec["type"]

    if vtype == "bool":
        if isinstance(raw_val, bool):
            return "1" if raw_val else "0"
        s = str(raw_val).strip().lower()
        if s in ("1", "true", "yes"):
            return "1"
        if s in ("0", "false", "no"):
            return "0"
        raise ValueError(f"{key} must be a boolean")

    if vtype == "int":
        try:
            iv = int(raw_val)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be an integer")
        if iv < spec["min"] or iv > spec["max"]:
            raise ValueError(f"{key} must be between {spec['min']} and {spec['max']}")
        return str(iv)

    if vtype == "float":
        try:
            fv = float(raw_val)
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a number")
        if fv < spec["min"] or fv > spec["max"]:
            raise ValueError(f"{key} must be between {spec['min']} and {spec['max']}")
        return str(fv)

    if vtype == "choice":
        sv = str(raw_val).strip()
        if sv not in spec["choices"]:
            raise ValueError(f"{key} must be one of {spec['choices']}")
        return sv

    sv = str(raw_val).strip()
    if any(ch in sv for ch in ("\n", "\r", ";", "`", "$(")):
        raise ValueError(f"{key} contains disallowed control characters")
    if key == "CORS_ORIGINS" and "*" in sv:
        raise ValueError("CORS_ORIGINS cannot contain wildcard '*'")
    return sv


def _has_active_experiment(db: Session) -> bool:
    active = (
        db.query(ExperimentRun)
        .filter(
            ExperimentRun.status.in_(
                ["STARTING_SERVER", "WAITING_FOR_CLIENTS", "RUNNING", "STOPPING"]
            )
        )
        .first()
    )
    return active is not None


def get_system_config(db: Session) -> Dict[str, Any]:
    entries = {e.key: e for e in db.query(SystemConfigEntry).all()}
    items: List[Dict[str, Any]] = []
    restart_keys: List[str] = []

    for key, spec in CONFIG_ALLOWLIST.items():
        entry = entries.get(key)
        is_secret = spec["is_secret"]
        if is_secret:
            configured = bool(entry and entry.value_encrypted)
            display_val = "••••••••" if configured else ""
        else:
            env_val = os.getenv(key)
            display_val = entry.value_plain if entry and entry.value_plain is not None else (
                env_val if env_val is not None else str(spec["default"])
            )
            configured = True

        if entry and spec["lifecycle"] in ("backend_restart", "server_restart", "agent_restart"):
            restart_keys.append(key)

        items.append({
            "key": key,
            "category": spec["category"],
            "type": spec["type"],
            "choices": spec.get("choices"),
            "min": spec.get("min"),
            "max": spec.get("max"),
            "description": spec["description"],
            "is_secret": is_secret,
            "is_configured": configured,
            "value": display_val,
            "default": str(spec["default"]),
            "lifecycle": spec["lifecycle"],
            "experiment_locked": spec["experiment_locked"],
            "version": entry.version if entry else 0,
            "updated_at": entry.updated_at.isoformat() + "Z" if entry else None,
            "updated_by": entry.updated_by if entry else None,
        })

    audits = (
        db.query(SystemConfigAudit)
        .order_by(SystemConfigAudit.changed_at.desc())
        .limit(50)
        .all()
    )

    return {
        "items": items,
        "active_experiment": _has_active_experiment(db),
        "restart_required_keys": restart_keys,
        "audit_history": [
            {
                "id": a.id,
                "key": a.key,
                "action": a.action,
                "old_value": a.old_value_masked,
                "new_value": a.new_value_masked,
                "changed_by": a.changed_by,
                "changed_at": a.changed_at.isoformat() + "Z",
            }
            for a in audits
        ],
    }


def update_system_config(
    db: Session,
    updates: Dict[str, Any],
    admin_username: str,
    expected_versions: Optional[Dict[str, int]] = None,
) -> Tuple[List[str], List[str]]:
    if not updates:
        return [], []

    exp_active = _has_active_experiment(db)
    updated_keys: List[str] = []
    restart_required: List[str] = []

    for key, raw_val in updates.items():
        if key not in CONFIG_ALLOWLIST:
            raise ValueError(f"Unknown or disallowed configuration key: {key!r}")
        spec = CONFIG_ALLOWLIST[key]
        if exp_active and spec["experiment_locked"]:
            raise RuntimeError(f"Cannot modify {key} while an experiment is active.")

        normalized = _validate_value(key, raw_val)
        entry = db.query(SystemConfigEntry).filter(SystemConfigEntry.key == key).first()

        if expected_versions and key in expected_versions:
            current_ver = entry.version if entry else 0
            if current_ver != expected_versions[key]:
                raise RuntimeError(f"Concurrent update conflict for {key}")

        if spec["is_secret"]:
            if not normalized:
                continue
            old_masked = "••••••••" if (entry and entry.value_encrypted) else "(unset)"
            new_masked = "••••••••"
            enc = encrypt_secret(normalized)
            if not entry:
                entry = SystemConfigEntry(
                    key=key,
                    value_encrypted=enc,
                    is_secret=True,
                    version=1,
                    updated_by=admin_username,
                )
                db.add(entry)
            else:
                entry.value_encrypted = enc
                entry.version += 1
                entry.updated_by = admin_username
                entry.updated_at = datetime.utcnow()
        else:
            old_masked = entry.value_plain if entry else str(spec["default"])
            new_masked = normalized
            if not entry:
                entry = SystemConfigEntry(
                    key=key,
                    value_plain=normalized,
                    is_secret=False,
                    version=1,
                    updated_by=admin_username,
                )
                db.add(entry)
            else:
                entry.value_plain = normalized
                entry.version += 1
                entry.updated_by = admin_username
                entry.updated_at = datetime.utcnow()

        db.add(
            SystemConfigAudit(
                key=key,
                action="update",
                old_value_masked=old_masked,
                new_value_masked=new_masked,
                changed_by=admin_username,
            )
        )
        updated_keys.append(key)
        if spec["lifecycle"] != "runtime":
            restart_required.append(key)

    db.commit()
    return updated_keys, restart_required
