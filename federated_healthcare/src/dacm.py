"""
dacm.py
=======
Distribution-Aware Compensation Mechanism (DACM) Engine.

Provides fully federated, dynamic recovery after client unlearning/exclusion:
1. Dynamic surviving-client detection (no hardcoded hospital names).
2. Local class-count metadata calculation on client side (NO raw images transmitted).
3. Server-side DACM distribution audit using the logarithmic compensation formula:
       gamma_minority = minority_count / total_samples
       w = 1.0 + alpha * ln(tau_safe / gamma_minority) if gamma_minority < tau_safe else 1.0
   Generalized dynamically for BOTH binary classes (NORMAL=0 and PNEUMONIA=1).
4. Independent local recovery training on surviving clients using:
       criterion = nn.CrossEntropyLoss(weight=dacm_weights)
   with configurable regularization (DACM_WEIGHT_DECAY) and optional verified
   Opacus DP-SGD (DACM_USE_DP=1).
5. Sample-weighted Federated Averaging (FedAvg) aggregation into the recovered global model.
"""

import os
import sys
import copy
import argparse
from pathlib import Path
from typing import Optional, Dict, Any
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch
import torch.nn as nn
import numpy as np


class DACMRecoveryError(RuntimeError):
    """Raised when DACM local recovery training or aggregation fails."""
    pass


SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from paths import DATA_DIR, MODELS_DIR
from model import ChestCNN
from device_utils import get_device

CLASS_NAMES = ("NORMAL", "PNEUMONIA")


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean environment value for {name}: {raw!r}")


def _parse_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float environment value for {name}: {raw!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"Non-finite environment value for {name}: {raw!r}")
    return value


# ----------------------------------------------------------------------
# 1. Dynamic Surviving-Client Detection
# ----------------------------------------------------------------------

def discover_clients(excluded_clients=None) -> list[str]:
    """
    Dynamically discover eligible client IDs.

    Checks environment variable KNOWN_CLIENTS first; if not set,
    inspects DATA_DIR for available hospital directories.
    Filters out any client in excluded_clients.
    """
    if excluded_clients is None:
        excluded_set = set()
    elif isinstance(excluded_clients, str):
        excluded_set = {excluded_clients.strip().lower()}
    else:
        excluded_set = {str(c).strip().lower() for c in excluded_clients}

    detected = set()

    env_clients = os.environ.get("KNOWN_CLIENTS")
    if env_clients:
        for c in env_clients.split(","):
            c = c.strip()
            if c:
                detected.add(c)
    else:
        if DATA_DIR.exists():
            for p in DATA_DIR.iterdir():
                if p.is_dir() and (p / "train").exists():
                    name = p.name
                    parts = name.split("_")
                    if len(parts) == 2 and parts[0].lower() == "hospital":
                        canonical = f"Hospital_{parts[1].upper()}"
                    else:
                        canonical = name
                    detected.add(canonical)

    if not detected:
        detected = {"Hospital_A", "Hospital_B", "Hospital_C"}

    survivors = [c for c in sorted(detected) if c.strip().lower() not in excluded_set]
    return survivors


# ----------------------------------------------------------------------
# 2. Dynamic Local Class Counting (Client-Side Metadata Only)
# ----------------------------------------------------------------------

def get_client_class_counts(client_id: str, trainloader=None) -> dict:
    """
    Locally inspect the client's dataset to count training samples by class.

    Returns class-count metadata only:
        {"NORMAL": int, "PNEUMONIA": int, "TOTAL": int}
    """
    if trainloader is None:
        from utils import load_partitions
        trainloader, _, _ = load_partitions(client_id=client_id)

    dataset = trainloader.dataset

    if hasattr(dataset, "dataset") and hasattr(dataset, "indices") and hasattr(dataset.dataset, "targets"):
        targets = [dataset.dataset.targets[i] for i in dataset.indices]
        normal_count = sum(1 for t in targets if t == 0)
        pneumonia_count = sum(1 for t in targets if t == 1)
    elif hasattr(dataset, "targets"):
        normal_count = sum(1 for t in dataset.targets if t == 0)
        pneumonia_count = sum(1 for t in dataset.targets if t == 1)
    else:
        normal_count = 0
        pneumonia_count = 0
        for _, batch_labels in trainloader:
            normal_count += int(torch.sum(batch_labels == 0).item())
            pneumonia_count += int(torch.sum(batch_labels == 1).item())

    total = normal_count + pneumonia_count
    return {
        "NORMAL": int(normal_count),
        "PNEUMONIA": int(pneumonia_count),
        "TOTAL": int(total),
    }


# ----------------------------------------------------------------------
# 3. Server DACM Distribution Audit & Generalized Weight Calculation
# ----------------------------------------------------------------------

def audit_dacm_distribution(
    surviving_counts: dict,
    tau_safe: float = 0.50,
    alpha: float = 3.0,
    max_weight: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Audit pooled surviving class counts and compute generalized DACM weights.

    Dynamically identifies the minority class (NORMAL at index 0 or PNEUMONIA at
    index 1), computes gamma_minority = minority_count / total_samples, and if
    0 < gamma_minority < tau_safe applies:
        w = 1.0 + alpha * ln(tau_safe / gamma_minority)
    The majority class stays at 1.0. Extreme weights above ``max_weight`` are
    explicitly capped and logged. Zero class counts are handled explicitly
    without division-by-zero or non-finite values.
    """
    if not np.isfinite(tau_safe) or not (0.0 < tau_safe < 1.0):
        raise ValueError(f"DACM tau_safe must be finite and in (0, 1); got {tau_safe!r}")
    if not np.isfinite(alpha) or alpha < 0.0:
        raise ValueError(f"DACM alpha must be finite and >= 0; got {alpha!r}")

    if max_weight is None:
        max_weight = _parse_float_env("DACM_MAX_WEIGHT", 10.0)
    if not np.isfinite(max_weight) or max_weight < 1.0:
        raise ValueError(f"DACM max_weight must be finite and >= 1.0; got {max_weight!r}")

    total_normal = 0
    total_pneumonia = 0
    for cid, c in surviving_counts.items():
        n_val = int(c.get("NORMAL", 0))
        p_val = int(c.get("PNEUMONIA", 0))
        if n_val < 0 or p_val < 0:
            raise ValueError(
                f"Negative class count for client {cid!r}: NORMAL={n_val}, PNEUMONIA={p_val}"
            )
        total_normal += n_val
        total_pneumonia += p_val

    total = total_normal + total_pneumonia

    if total == 0:
        print("[DACM Warning] Total surviving samples is 0. Returning neutral weights [1.0, 1.0].")
        weights = torch.tensor([1.0, 1.0], dtype=torch.float32)
        return {
            "total_normal": 0,
            "total_pneumonia": 0,
            "total_samples": 0,
            "gamma_normal": 0.0,
            "gamma_pneumonia": 0.0,
            "minority_class": None,
            "minority_index": None,
            "minority_proportion": 0.0,
            "tau_safe": float(tau_safe),
            "alpha": float(alpha),
            "shortage_detected": False,
            "compensatory_weight": 1.0,
            "weight_capped": False,
            "weights": weights,
            "zero_class_warning": True,
        }

    gamma_normal = total_normal / total
    gamma_pneumonia = total_pneumonia / total

    print(f"\n[DACM Audit] Surviving NORMAL Samples    : {total_normal} ({gamma_normal * 100:.2f}%)")
    print(f"[DACM Audit] Surviving PNEUMONIA Samples : {total_pneumonia} ({gamma_pneumonia * 100:.2f}%)")
    print(f"[DACM Audit] Surviving Total Samples     : {total}")
    print(f"[DACM Audit] Safety Threshold (tau_safe) : {tau_safe * 100:.2f}%")

    if total_normal == 0 or total_pneumonia == 0:
        empty_class = "NORMAL" if total_normal == 0 else "PNEUMONIA"
        print(
            f"[DACM Warning] Class {empty_class} has 0 surviving samples; cannot compute "
            "finite logarithmic weight (division by zero). Returning safe neutral weights [1.0, 1.0]."
        )
        weights = torch.tensor([1.0, 1.0], dtype=torch.float32)
        return {
            "total_normal": total_normal,
            "total_pneumonia": total_pneumonia,
            "total_samples": total,
            "gamma_normal": float(gamma_normal),
            "gamma_pneumonia": float(gamma_pneumonia),
            "minority_class": empty_class,
            "minority_index": 0 if empty_class == "NORMAL" else 1,
            "minority_proportion": 0.0,
            "tau_safe": float(tau_safe),
            "alpha": float(alpha),
            "shortage_detected": False,
            "compensatory_weight": 1.0,
            "weight_capped": False,
            "weights": weights,
            "zero_class_warning": True,
        }

    if total_normal == total_pneumonia:
        print("[DACM Audit] Surviving classes are exactly balanced (50.00% / 50.00%). Weights remain [1.0, 1.0].")
        weights = torch.tensor([1.0, 1.0], dtype=torch.float32)
        return {
            "total_normal": total_normal,
            "total_pneumonia": total_pneumonia,
            "total_samples": total,
            "gamma_normal": float(gamma_normal),
            "gamma_pneumonia": float(gamma_pneumonia),
            "minority_class": None,
            "minority_index": None,
            "minority_proportion": 0.5,
            "tau_safe": float(tau_safe),
            "alpha": float(alpha),
            "shortage_detected": False,
            "compensatory_weight": 1.0,
            "weight_capped": False,
            "weights": weights,
            "zero_class_warning": False,
        }

    if total_normal < total_pneumonia:
        minority_class = "NORMAL"
        minority_index = 0
        gamma_minority = gamma_normal
    else:
        minority_class = "PNEUMONIA"
        minority_index = 1
        gamma_minority = gamma_pneumonia

    weight_list = [1.0, 1.0]
    shortage_detected = gamma_minority < tau_safe
    weight_capped = False
    compensatory_weight = 1.0

    if shortage_detected:
        raw_w = float(1.0 + alpha * np.log(tau_safe / gamma_minority))
        if not np.isfinite(raw_w) or raw_w <= 0.0:
            raise ValueError(f"Computed non-finite or non-positive DACM weight: {raw_w!r}")
        if raw_w > max_weight:
            print(
                f"[DACM Warning] Raw compensatory weight {raw_w:.4f} exceeds max_weight "
                f"{max_weight:.4f}; clamping to prevent gradient instability."
            )
            compensatory_weight = float(max_weight)
            weight_capped = True
        else:
            compensatory_weight = raw_w
        weight_list[minority_index] = compensatory_weight
        print(
            f"[DACM Trigger] Minority class '{minority_class}' (index={minority_index}) "
            f"shortage detected: {gamma_minority * 100:.2f}% < {tau_safe * 100:.2f}%."
        )
        print(
            f"[DACM Trigger] Final class weights: "
            f"[NORMAL={weight_list[0]:.4f}, PNEUMONIA={weight_list[1]:.4f}]"
        )
    else:
        print(
            f"[DACM Audit] Minority class '{minority_class}' ({gamma_minority * 100:.2f}%) "
            f">= safety threshold ({tau_safe * 100:.2f}%). Weights remain [1.0000, 1.0000]."
        )

    weights = torch.tensor(weight_list, dtype=torch.float32)
    if not torch.all(torch.isfinite(weights)) or not torch.all(weights > 0):
        raise ValueError(f"DACM weights must be finite and positive; got {weights}")

    return {
        "total_normal": total_normal,
        "total_pneumonia": total_pneumonia,
        "total_samples": total,
        "gamma_normal": float(gamma_normal),
        "gamma_pneumonia": float(gamma_pneumonia),
        "minority_class": minority_class,
        "minority_index": minority_index,
        "minority_proportion": float(gamma_minority),
        "tau_safe": float(tau_safe),
        "alpha": float(alpha),
        "shortage_detected": bool(shortage_detected),
        "compensatory_weight": float(compensatory_weight),
        "weight_capped": weight_capped,
        "weights": weights,
        "zero_class_warning": False,
    }


def calculate_dacm_weights(
    surviving_counts: dict,
    tau_safe: float = 0.50,
    alpha: float = 3.0,
    max_weight: Optional[float] = None,
) -> torch.Tensor:
    """
    Compute generalized DACM class weight tensor ``[w_NORMAL, w_PNEUMONIA]``.
    """
    audit = audit_dacm_distribution(
        surviving_counts=surviving_counts,
        tau_safe=tau_safe,
        alpha=alpha,
        max_weight=max_weight,
    )
    return audit["weights"]


calculate_dacu_weights = calculate_dacm_weights


# ----------------------------------------------------------------------
# 4. Client Independent Local Recovery Training
# ----------------------------------------------------------------------

def _validate_dacm_weights_tensor(dacm_weights: torch.Tensor) -> torch.Tensor:
    if not isinstance(dacm_weights, torch.Tensor):
        dacm_weights = torch.as_tensor(dacm_weights, dtype=torch.float32)
    else:
        dacm_weights = dacm_weights.to(dtype=torch.float32)
    if dacm_weights.numel() != 2:
        raise ValueError(f"Expected 2 class weights [NORMAL, PNEUMONIA], got shape {tuple(dacm_weights.shape)}")
    if not torch.all(torch.isfinite(dacm_weights)) or not torch.all(dacm_weights > 0):
        raise ValueError(f"DACM weights must be finite and positive, got {dacm_weights.tolist()}")
    return dacm_weights


def _build_recovery_optimizer(
    params,
    lr: float,
    weight_decay: float,
    optimizer_name: str,
) -> torch.optim.Optimizer:
    opt_key = optimizer_name.strip().lower()
    if opt_key == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=weight_decay)
    if opt_key == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported DACM recovery optimizer {optimizer_name!r}; expected 'sgd' or 'adam'.")


def train_local_recovery(
    local_model: nn.Module,
    trainloader,
    dacm_weights: torch.Tensor,
    epochs: int = 2,
    lr: float = 1e-3,
    device=None,
    client_id: str = "Client",
    weight_decay: Optional[float] = None,
    optimizer_name: Optional[str] = None,
    use_dp: Optional[bool] = None,
    dp_noise_multiplier: Optional[float] = None,
    dp_max_grad_norm: Optional[float] = None,
    dp_delta: Optional[float] = None,
    dp_accountant: Optional[str] = None,
    return_stats: bool = False,
):
    """
    Train a LOCAL COPY of the model for DACM recovery.

    Uses ``nn.CrossEntropyLoss(weight=dacm_weights)``, configurable L2
    ``weight_decay`` (default ``DACM_WEIGHT_DECAY=0.0001``), and configurable
    optimizer (``DACM_RECOVERY_OPTIMIZER=sgd``).

    When ``use_dp=True`` (opt-in via ``DACM_USE_DP=1``), genuinely attaches
    Opacus ``PrivacyEngine`` + ``DPOptimizer`` with per-sample clipping and
    Gaussian noise, validates module compatibility, and tracks privacy spend.
    Otherwise explicitly records non-DP recovery.

    Returns:
        (trained_local_model, n_samples) by default, or
        (trained_local_model, n_samples, stats_dict) when ``return_stats=True``.
    """
    if epochs < 1:
        raise ValueError(f"Recovery epochs must be >= 1, got {epochs}")
    if not np.isfinite(lr) or lr <= 0.0:
        raise ValueError(f"Recovery learning rate must be finite and > 0, got {lr!r}")

    if weight_decay is None:
        weight_decay = _parse_float_env("DACM_WEIGHT_DECAY", 1e-4)
    if not np.isfinite(weight_decay) or weight_decay < 0.0:
        raise ValueError(f"DACM weight_decay must be finite and >= 0, got {weight_decay!r}")

    if optimizer_name is None:
        optimizer_name = os.environ.get("DACM_RECOVERY_OPTIMIZER", "sgd").strip().lower()

    if use_dp is None:
        use_dp = _parse_bool_env("DACM_USE_DP", False)

    dacm_weights = _validate_dacm_weights_tensor(dacm_weights)

    if device is None:
        force_cpu = _parse_bool_env("FORCE_CPU", False)
        device = torch.device("cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))

    local_model.to(device)
    local_model.train()

    criterion = nn.CrossEntropyLoss(weight=dacm_weights.to(device))
    optimizer = _build_recovery_optimizer(
        local_model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        optimizer_name=optimizer_name,
    )

    dataset_obj = getattr(trainloader, "dataset", None)
    dataset_sample_count = len(dataset_obj) if dataset_obj is not None and hasattr(dataset_obj, "__len__") else None

    stats: Dict[str, Any] = {
        "client_id": client_id,
        "epochs": int(epochs),
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "optimizer": optimizer_name,
        "dp_requested": bool(use_dp),
        "dp_active": False,
        "dp_verified": False,
        "epsilon": None,
        "delta": None,
        "noise_multiplier": None,
        "max_grad_norm": None,
        "accountant": None,
        "optimizer_steps": 0,
        "batches": 0,
        "epoch_losses": [],
    }

    if use_dp:
        from opacus import PrivacyEngine
        from opacus.optimizers import DPOptimizer
        from opacus.validators import ModuleValidator

        if dp_noise_multiplier is None:
            dp_noise_multiplier = _parse_float_env("DP_NOISE_MULTIPLIER", 0.3)
        if dp_max_grad_norm is None:
            dp_max_grad_norm = _parse_float_env("DP_MAX_GRAD_NORM", 1.0)
        if dp_delta is None:
            dp_delta = _parse_float_env("DP_DELTA", 1e-5)
        if dp_accountant is None:
            dp_accountant = os.environ.get("DP_ACCOUNTANT", "prv").strip().lower()

        if dp_noise_multiplier <= 0 or dp_max_grad_norm <= 0 or not (0.0 < dp_delta < 1.0):
            raise ValueError(
                "DP recovery requires noise_multiplier > 0, max_grad_norm > 0, and 0 < delta < 1."
            )

        if not ModuleValidator.is_valid(local_model):
            errors = ModuleValidator.validate(local_model, strict=False)
            raise DACMRecoveryError(
                f"Model architecture is incompatible with Opacus DP-SGD recovery: {errors}"
            )

        privacy_engine = PrivacyEngine(accountant=dp_accountant)
        private_result = privacy_engine.make_private(
            module=local_model,
            optimizer=optimizer,
            data_loader=trainloader,
            noise_multiplier=dp_noise_multiplier,
            max_grad_norm=dp_max_grad_norm,
        )
        if len(private_result) == 4:
            private_net, dp_optimizer, dp_loader, _ = private_result
        else:
            private_net, dp_optimizer, dp_loader = private_result

        if not isinstance(dp_optimizer, DPOptimizer) or getattr(private_net, "_module", None) is not local_model:
            raise DACMRecoveryError("Failed to attach Opacus DPOptimizer to recovery model.")

        private_net.to(device)
        private_net.train()

        for epoch in range(epochs):
            epoch_loss = 0.0
            batch_count = 0
            for images, labels in dp_loader:
                if labels.size(0) == 0:
                    continue
                images, labels = images.to(device), labels.to(device)
                dp_optimizer.zero_grad()
                outputs = private_net(images)
                loss = criterion(outputs, labels)
                loss.backward()
                dp_optimizer.step()
                epoch_loss += loss.item()
                batch_count += 1
                stats["batches"] += 1
                stats["optimizer_steps"] += 1

            avg_loss = epoch_loss / max(batch_count, 1)
            stats["epoch_losses"].append(float(avg_loss))
            print(
                f"  [DACM DP Recovery] {client_id:<12} | Epoch {epoch+1}/{epochs} | "
                f"avg_loss={avg_loss:.4f} | steps={stats['optimizer_steps']}"
            )

        n_samples = int(dataset_sample_count) if dataset_sample_count is not None else 0
        if dataset_sample_count is None:
            for _, labels in trainloader:
                n_samples += int(labels.size(0))

        eps = float(privacy_engine.get_epsilon(delta=dp_delta))
        stats.update({
            "dp_active": True,
            "dp_verified": True,
            "epsilon": eps,
            "delta": float(dp_delta),
            "noise_multiplier": float(dp_noise_multiplier),
            "max_grad_norm": float(dp_max_grad_norm),
            "accountant": dp_accountant,
        })
        if hasattr(private_net, "remove_hooks"):
            private_net.remove_hooks()
        return (local_model, n_samples, stats) if return_stats else (local_model, n_samples)

    # Standard (non-DP) weighted SGD/Adam recovery
    n_samples = 0
    for epoch in range(epochs):
        epoch_loss = 0.0
        batch_count = 0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = local_model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            batch_count += 1
            stats["batches"] += 1
            stats["optimizer_steps"] += 1
            if epoch == 0:
                n_samples += int(labels.size(0))

        avg_loss = epoch_loss / max(batch_count, 1)
        stats["epoch_losses"].append(float(avg_loss))
        print(
            f"  [DACM Local Training] {client_id:<12} | Epoch {epoch+1}/{epochs} | "
            f"avg_loss={avg_loss:.4f} | samples={n_samples}"
        )

    return (local_model, n_samples, stats) if return_stats else (local_model, n_samples)


def train_concurrent_recovery(
    unlearned_model: nn.Module,
    surviving_loaders: dict,
    dacm_weights: torch.Tensor,
    epochs: int = 2,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
    client_ids: Optional[list[str]] = None,
    concurrent: bool = True,
    max_workers: Optional[int] = None,
    weight_decay: Optional[float] = None,
    optimizer_name: Optional[str] = None,
    use_dp: Optional[bool] = None,
    dp_noise_multiplier: Optional[float] = None,
    dp_max_grad_norm: Optional[float] = None,
    dp_delta: Optional[float] = None,
    dp_accountant: Optional[str] = None,
    return_stats: bool = False,
):
    """
    Train local recovery models across surviving clients concurrently or sequentially.

    Guarantees:
    1. Each worker starts from an independent copy (deepcopy) of unlearned_model.
    2. No mutable model state is shared across workers.
    3. Each worker trains on its client-specific DataLoader only.
    4. Explicit error handling: worker exceptions abort aggregation and raise DACMRecoveryError.
    5. Returns (model, n_samples) tuples ordered consistently by canonical client_ids
       (or (results, stats_by_client) when ``return_stats=True``).
    """
    if device is None:
        force_cpu = _parse_bool_env("FORCE_CPU", False)
        device = torch.device("cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))

    if client_ids is None:
        client_ids = sorted(surviving_loaders.keys())

    if not client_ids:
        raise DACMRecoveryError("No surviving clients provided for recovery training.")

    missing_loaders = [cid for cid in client_ids if cid not in surviving_loaders]
    if missing_loaders:
        raise DACMRecoveryError(f"Missing trainloaders for surviving clients: {missing_loaders}")

    effective_use_dp = _parse_bool_env("DACM_USE_DP", False) if use_dp is None else bool(use_dp)

    def _train_single_client(cid: str) -> tuple[str, nn.Module, int, Dict[str, Any]]:
        local_clone = copy.deepcopy(unlearned_model)
        loader = surviving_loaders[cid]
        trained_local, n_samples, client_stats = train_local_recovery(
            local_model=local_clone,
            trainloader=loader,
            dacm_weights=dacm_weights,
            epochs=epochs,
            lr=lr,
            device=device,
            client_id=cid,
            weight_decay=weight_decay,
            optimizer_name=optimizer_name,
            use_dp=effective_use_dp,
            dp_noise_multiplier=dp_noise_multiplier,
            dp_max_grad_norm=dp_max_grad_norm,
            dp_delta=dp_delta,
            dp_accountant=dp_accountant,
            return_stats=True,
        )
        return cid, trained_local, n_samples, client_stats

    env_max = os.environ.get("DACM_MAX_WORKERS")
    if max_workers is None and env_max:
        try:
            max_workers = int(env_max)
        except ValueError:
            pass

    # Opacus hooks on a shared process/CUDA stream are executed sequentially for safety.
    use_concurrent = (
        concurrent
        and not effective_use_dp
        and len(client_ids) > 1
        and (max_workers is None or max_workers > 1)
    )

    stats_by_client: Dict[str, Dict[str, Any]] = {}

    if not use_concurrent:
        mode_note = "sequential (DP hook safety)" if effective_use_dp and concurrent else "sequential"
        print(f"\n[DACM Recovery] Executing local recovery ({mode_note}) for {len(client_ids)} client(s)...")
        results = {}
        for cid in client_ids:
            try:
                _, trained_local, n_samples, c_stats = _train_single_client(cid)
                results[cid] = (trained_local, n_samples)
                stats_by_client[cid] = c_stats
            except Exception as exc:
                err_msg = f"Recovery training failed for client '{cid}': {exc}"
                print(f"[DACM ERROR] {err_msg}")
                raise DACMRecoveryError(err_msg) from exc
        ordered_results = [results[cid] for cid in client_ids]
        return (ordered_results, stats_by_client) if return_stats else ordered_results

    workers = min(len(client_ids), max_workers) if max_workers else len(client_ids)
    print(
        f"\n[DACM Recovery] Executing concurrent local recovery for {len(client_ids)} clients "
        f"(max_workers={workers}, device={device})..."
    )

    results = {}
    failures = {}

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dacm_worker") as executor:
        future_to_cid = {
            executor.submit(_train_single_client, cid): cid
            for cid in client_ids
        }
        for future in as_completed(future_to_cid):
            cid = future_to_cid[future]
            try:
                _, trained_local, n_samples, c_stats = future.result()
                results[cid] = (trained_local, n_samples)
                stats_by_client[cid] = c_stats
            except Exception as exc:
                failures[cid] = exc
                print(f"[DACM ERROR] Worker failed for surviving client '{cid}': {exc}")

    if failures:
        err_msg = (
            f"[DACM FATAL] {len(failures)} recovery worker(s) failed during training: "
            + ", ".join(f"{c}: {repr(e)}" for c, e in failures.items())
            + "\n[DACM FATAL] Safe policy enforced: Incomplete or corrupted updates will NOT be aggregated."
        )
        print(f"\n{err_msg}")
        raise DACMRecoveryError(err_msg)

    ordered_results = [results[cid] for cid in client_ids]
    return (ordered_results, stats_by_client) if return_stats else ordered_results


# ----------------------------------------------------------------------
# 5. Server Weighted FedAvg Aggregation (Single Authoritative Implementation)
# ----------------------------------------------------------------------

def fedavg_aggregate(
    local_models_with_sizes: list,
    base_model: nn.Module,
    device=None,
) -> nn.Module:
    """
    Federated Averaging (FedAvg) aggregation weighted by sample counts:
        theta_recovered = sum_k (n_k / N) * theta_k
    """
    if device is None:
        device = get_device()

    total_samples = sum(n for _, n in local_models_with_sizes)
    if total_samples <= 0:
        print("[WARNING] FedAvg: total_samples<=0, returning base model clone.")
        return copy.deepcopy(base_model)

    agg_state = OrderedDict()
    ref_state = base_model.state_dict()
    for key in ref_state:
        agg_state[key] = torch.zeros_like(ref_state[key], dtype=torch.float32, device=device)

    for local_model, n in local_models_with_sizes:
        if n < 0:
            raise ValueError(f"FedAvg sample count cannot be negative: {n}")
        weight = n / total_samples
        local_state = local_model.state_dict()
        for key in agg_state:
            agg_state[key] += weight * local_state[key].float().to(device)

    aggregated = copy.deepcopy(base_model)
    aggregated.load_state_dict(
        {k: v.to(ref_state[k].dtype) for k, v in agg_state.items()},
        strict=True,
    )
    aggregated.to(device)
    return aggregated


# ----------------------------------------------------------------------
# 6. Full Dynamic Federated DACM Recovery Orchestrator
# ----------------------------------------------------------------------

def execute_dacm_recovery(
    unlearned_model: Optional[nn.Module] = None,
    unlearned_model_path: Optional[str] = None,
    excluded_client: Optional[str] = None,
    surviving_clients: Optional[list[str]] = None,
    active_clients: Optional[set[str]] = None,
    tau_safe: float = 0.50,
    alpha: float = 3.0,
    epochs: int = 2,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
    save_path: Optional[str] = None,
    concurrent: bool = True,
    max_workers: Optional[int] = None,
    weight_decay: Optional[float] = None,
    optimizer_name: Optional[str] = None,
    use_dp: Optional[bool] = None,
) -> tuple[nn.Module, torch.Tensor, dict, list]:
    """
    Execute fully federated and dynamic DACM recovery.
    """
    if device is None:
        force_cpu = _parse_bool_env("FORCE_CPU", False)
        device = torch.device("cpu" if force_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))

    if unlearned_model is None:
        if unlearned_model_path is None:
            candidates = [
                MODELS_DIR / f"unlearned_{excluded_client}_b_quantized.pth" if excluded_client else None,
                MODELS_DIR / "unlearned_baseline_model.pth",
                MODELS_DIR / "global_model_b_quantized.pth",
                MODELS_DIR / "global_model_a_pure.pth",
            ]
            for c in candidates:
                if c and c.exists():
                    unlearned_model_path = str(c)
                    break

        if not unlearned_model_path or not Path(unlearned_model_path).exists():
            raise FileNotFoundError(f"Unlearned model checkpoint not found at: {unlearned_model_path}")

        print(f"[DACM] Loading starting model from: {unlearned_model_path}")
        unlearned_model = ChestCNN().to(device)
        loaded_ckpt = torch.load(unlearned_model_path, map_location=device)
        if isinstance(loaded_ckpt, dict) and "state_dict" in loaded_ckpt:
            loaded_ckpt = loaded_ckpt["state_dict"]
        unlearned_model.load_state_dict(loaded_ckpt)
    else:
        unlearned_model.to(device)

    if unlearned_model is None:
        raise DACMRecoveryError("Unable to resolve a starting model for DACM recovery.")

    if surviving_clients is None:
        if active_clients is not None:
            excluded_norm = {excluded_client.strip().lower()} if excluded_client else set()
            surviving_clients = [c for c in sorted(active_clients) if c.strip().lower() not in excluded_norm]
        else:
            surviving_clients = discover_clients(excluded_clients=[excluded_client] if excluded_client else None)

    if not surviving_clients:
        raise ValueError(f"No surviving clients found after excluding '{excluded_client}'!")

    print("\n" + "=" * 60)
    print("Initiating Federated Dynamic DACM Recovery")
    print("=" * 60)
    print(f"[DACM] Excluded Client    : {excluded_client or 'None'}")
    print(f"[DACM] Surviving Clients   : {surviving_clients}")
    print(f"[DACM] Target Device       : {device}")
    print(f"[DACM] Recovery Epochs     : {epochs} (independent per client)")
    print(f"[DACM] Learning Rate       : {lr}")
    print(f"[DACM] Execution Mode      : {'Concurrent' if concurrent else 'Sequential'}")

    from utils import load_partitions

    surviving_counts = {}
    surviving_loaders = {}

    print("\n[DACM] Collecting class-count metadata from surviving clients...")
    for cid in surviving_clients:
        tr, _, _ = load_partitions(client_id=cid, train_augment=True)
        counts = get_client_class_counts(cid, trainloader=tr)
        surviving_counts[cid] = counts
        surviving_loaders[cid] = tr
        print(
            f"  [Client Metadata] {cid:<12} -> NORMAL: {counts['NORMAL']:<5} "
            f"PNEUMONIA: {counts['PNEUMONIA']:<5} TOTAL: {counts['TOTAL']:<5} (images remain local)"
        )

    dacm_weights = calculate_dacm_weights(surviving_counts, tau_safe=tau_safe, alpha=alpha)

    print("\n[DACM] Launching independent local recovery on surviving clients...")
    local_models_with_sizes = train_concurrent_recovery(
        unlearned_model=unlearned_model,
        surviving_loaders=surviving_loaders,
        dacm_weights=dacm_weights,
        epochs=epochs,
        lr=lr,
        device=device,
        client_ids=surviving_clients,
        concurrent=concurrent,
        max_workers=max_workers,
        weight_decay=weight_decay,
        optimizer_name=optimizer_name,
        use_dp=use_dp,
    )

    print(f"\n[DACM] FedAvg aggregating updates from {len(local_models_with_sizes)} surviving clients...")
    recovered_model = fedavg_aggregate(local_models_with_sizes, unlearned_model, device=device)
    print("[DACM] Federated aggregation complete.")

    if save_path is None:
        if excluded_client:
            save_path = str(MODELS_DIR / f"dacm_recovered_{excluded_client}.pth")
        else:
            save_path = str(MODELS_DIR / "dacm_compensated_model.pth")

    save_path_obj = Path(save_path)
    save_path_obj.parent.mkdir(parents=True, exist_ok=True)
    torch.save(recovered_model.state_dict(), str(save_path_obj))
    print(f"\n[SUCCESS] Recovered model saved to: {save_path_obj}")

    if excluded_client and excluded_client.lower() == "hospital_b":
        compat_path = MODELS_DIR / "dacm_compensated_model.pth"
        torch.save(recovered_model.state_dict(), str(compat_path))
        compat_dacu_path = MODELS_DIR / "dacu_compensated_model.pth"
        torch.save(recovered_model.state_dict(), str(compat_dacu_path))
        print(f"[SUCCESS] Compatibility checkpoints updated: {compat_path}, {compat_dacu_path}")

    return recovered_model, dacm_weights, surviving_counts, surviving_clients


execute_dacu_recovery = execute_dacm_recovery


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dynamic Federated DACM Recovery Protocol")
    parser.add_argument("--exclude", type=str, default="Hospital_B")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--tau-safe", type=float, default=0.50)
    parser.add_argument("--alpha", type=float, default=3.0)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--optimizer", type=str, default=None)
    parser.add_argument("--save-path", type=str, default=None)
    parser.add_argument("--concurrent", action="store_true", default=True)
    parser.add_argument("--sequential", dest="concurrent", action="store_false")
    parser.add_argument("--max-workers", type=int, default=None)

    args = parser.parse_args()
    execute_dacm_recovery(
        excluded_client=args.exclude,
        unlearned_model_path=args.model_path,
        tau_safe=args.tau_safe,
        alpha=args.alpha,
        epochs=args.epochs,
        lr=args.lr,
        save_path=args.save_path,
        concurrent=args.concurrent,
        max_workers=args.max_workers,
        weight_decay=args.weight_decay,
        optimizer_name=args.optimizer,
    )
