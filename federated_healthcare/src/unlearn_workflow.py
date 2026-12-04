"""
unlearn_workflow.py
===================
Post-training unlearning, DACM recovery, and forgetting verification orchestrator.

Pipeline:
    1. Load and validate configuration (.env + overrides) and set seeds.
    2. Load global model and client partitions (patient-grouped splits, separate
       training augmentation vs. deterministic evaluation transforms).
    3. Stage 1 evaluation (Original global model) on surviving AND target clients.
    4. Gradient-ascent unlearning on target client.
    5. Stage 2 evaluation (After Unlearning) on surviving AND target clients.
    6. Generalized DACM distribution audit (supports NORMAL or PNEUMONIA minority).
    7. Stage 3 DACM recovery via dacm.train_concurrent_recovery + dacm.fedavg_aggregate
       (supports configurable regularization and optional verified Opacus DP-SGD).
    8. Stage 3 evaluation (After DACM Recovery) on surviving AND target clients.
    9. Optional Stage 4 comparison against an independent Retrained (surviving-only)
       reference model.
   10. Forgetting assessment (target loss/confidence distributions, MIA AUC,
       parameter distances, logit/probability divergence).
   11. Persist isolated, non-overwriting experiment artifacts under a unique run ID.
"""

import csv
import copy
import json
import os
import random
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from env_config import load_environment_file

_LOADED_ENV_FILE = load_environment_file([
    Path.cwd() / ".env",
    SRC_DIR / ".env",
    SRC_DIR.parent / ".env",
    SRC_DIR.parent.parent / ".env",
])

from paths import MODELS_DIR, RESULTS_DIR
from device_utils import get_device
from model import ChestCNN


def _parse_bool(raw: Optional[str], name: str, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean configuration for {name}: {raw!r}")


def _parse_float(raw: Optional[str], name: str, default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float configuration for {name}: {raw!r}") from exc
    if not np.isfinite(value):
        raise ValueError(f"Non-finite configuration for {name}: {raw!r}")
    return value


def _parse_int(raw: Optional[str], name: str, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer configuration for {name}: {raw!r}") from exc


def get_effective_unlearn_config() -> Dict[str, Any]:
    """Read and validate unlearning and DACM configuration from os.environ."""
    use_dp = _parse_bool(os.environ.get("USE_DP"), "USE_DP", False)
    use_quant = _parse_bool(os.environ.get("USE_QUANTIZATION"), "USE_QUANTIZATION", True)
    suffix = "c_dp" if use_dp else ("b_quantized" if use_quant else "a_pure")

    unlearn_lr = _parse_float(os.environ.get("UNLEARN_LR"), "UNLEARN_LR", 1e-4)
    unlearn_steps = _parse_int(os.environ.get("UNLEARN_STEPS"), "UNLEARN_STEPS", 2)
    unlearn_max_grad_norm = _parse_float(os.environ.get("UNLEARN_MAX_GRAD_NORM"), "UNLEARN_MAX_GRAD_NORM", 1.0)
    if unlearn_lr <= 0.0:
        raise ValueError(f"UNLEARN_LR must be > 0, got {unlearn_lr}")
    if unlearn_steps < 1:
        raise ValueError(f"UNLEARN_STEPS must be >= 1, got {unlearn_steps}")
    if unlearn_max_grad_norm <= 0.0:
        unlearn_max_grad_norm = None

    dacm_tau_safe = _parse_float(os.environ.get("DACM_TAU_SAFE"), "DACM_TAU_SAFE", 0.50)
    dacm_alpha = _parse_float(os.environ.get("DACM_ALPHA"), "DACM_ALPHA", 3.0)
    dacm_recovery_epochs = _parse_int(os.environ.get("DACM_RECOVERY_EPOCHS"), "DACM_RECOVERY_EPOCHS", 2)
    dacm_recovery_lr = _parse_float(os.environ.get("DACM_RECOVERY_LR"), "DACM_RECOVERY_LR", 1e-3)
    dacm_weight_decay = _parse_float(os.environ.get("DACM_WEIGHT_DECAY"), "DACM_WEIGHT_DECAY", 1e-4)
    dacm_max_weight = _parse_float(os.environ.get("DACM_MAX_WEIGHT"), "DACM_MAX_WEIGHT", 10.0)
    dacm_optimizer = os.environ.get("DACM_RECOVERY_OPTIMIZER", "sgd").strip().lower()
    dacm_use_dp = _parse_bool(os.environ.get("DACM_USE_DP"), "DACM_USE_DP", False)

    if not (0.0 < dacm_tau_safe < 1.0):
        raise ValueError(f"DACM_TAU_SAFE must be in (0, 1), got {dacm_tau_safe}")
    if dacm_alpha < 0.0:
        raise ValueError(f"DACM_ALPHA must be >= 0, got {dacm_alpha}")
    if dacm_recovery_epochs < 1:
        raise ValueError(f"DACM_RECOVERY_EPOCHS must be >= 1, got {dacm_recovery_epochs}")
    if dacm_recovery_lr <= 0.0:
        raise ValueError(f"DACM_RECOVERY_LR must be > 0, got {dacm_recovery_lr}")
    if dacm_weight_decay < 0.0:
        raise ValueError(f"DACM_WEIGHT_DECAY must be >= 0, got {dacm_weight_decay}")
    if dacm_optimizer not in ("sgd", "adam"):
        raise ValueError(f"DACM_RECOVERY_OPTIMIZER must be 'sgd' or 'adam', got {dacm_optimizer!r}")

    dp_noise = _parse_float(os.environ.get("DP_NOISE_MULTIPLIER"), "DP_NOISE_MULTIPLIER", 0.3)
    dp_max_grad_norm = _parse_float(os.environ.get("DP_MAX_GRAD_NORM"), "DP_MAX_GRAD_NORM", 1.0)
    dp_delta = _parse_float(os.environ.get("DP_DELTA"), "DP_DELTA", 1e-5)
    dp_accountant = os.environ.get("DP_ACCOUNTANT", "prv").strip().lower()

    split_seed = _parse_int(os.environ.get("SPLIT_SEED"), "SPLIT_SEED", 42)
    experiment_seed = _parse_int(os.environ.get("EXPERIMENT_SEED"), "EXPERIMENT_SEED", split_seed)
    train_ratio = _parse_float(os.environ.get("TRAIN_RATIO"), "TRAIN_RATIO", 0.70)
    val_ratio = _parse_float(os.environ.get("VALIDATION_RATIO"), "VALIDATION_RATIO", 0.15)
    test_ratio = _parse_float(os.environ.get("TEST_RATIO"), "TEST_RATIO", 0.15)

    retrained_ref_path = os.environ.get("RETRAINED_REF_MODEL_PATH", "").strip() or None
    save_legacy = _parse_bool(os.environ.get("SAVE_LEGACY_UNLEARN_CHECKPOINTS"), "SAVE_LEGACY_UNLEARN_CHECKPOINTS", False)
    unlearn_run_id = os.environ.get("UNLEARN_RUN_ID", "").strip() or None
    eval_split = os.environ.get("UNLEARN_EVAL_SPLIT", "test").strip().lower()
    if eval_split not in ("test", "validation"):
        raise ValueError(f"UNLEARN_EVAL_SPLIT must be 'test' or 'validation', got {eval_split!r}")
    stop_on_collapse = _parse_bool(os.environ.get("UNLEARN_STOP_ON_COLLAPSE"), "UNLEARN_STOP_ON_COLLAPSE", False)

    return {
        "env_file": str(_LOADED_ENV_FILE) if _LOADED_ENV_FILE else None,
        "use_dp": use_dp,
        "use_quantization": use_quant,
        "suffix": suffix,
        "unlearn_lr": unlearn_lr,
        "unlearn_steps": unlearn_steps,
        "unlearn_max_grad_norm": unlearn_max_grad_norm,
        "dacm_tau_safe": dacm_tau_safe,
        "dacm_alpha": dacm_alpha,
        "dacm_recovery_epochs": dacm_recovery_epochs,
        "dacm_recovery_lr": dacm_recovery_lr,
        "dacm_weight_decay": dacm_weight_decay,
        "dacm_max_weight": dacm_max_weight,
        "dacm_recovery_optimizer": dacm_optimizer,
        "dacm_use_dp": dacm_use_dp,
        "dp_noise_multiplier": dp_noise,
        "dp_max_grad_norm": dp_max_grad_norm,
        "dp_delta": dp_delta,
        "dp_accountant": dp_accountant,
        "split_seed": split_seed,
        "experiment_seed": experiment_seed,
        "train_ratio": train_ratio,
        "validation_ratio": val_ratio,
        "test_ratio": test_ratio,
        "retrained_ref_model_path": retrained_ref_path,
        "save_legacy_checkpoints": save_legacy,
        "unlearn_run_id": unlearn_run_id,
        "eval_split": eval_split,
        "stop_on_collapse": stop_on_collapse,
    }


def _get_known_clients() -> set:
    if "KNOWN_CLIENTS" in os.environ:
        return {c.strip() for c in os.environ["KNOWN_CLIENTS"].split(",") if c.strip()}
    from dacm import discover_clients
    return set(discover_clients())


_INIT_CFG = get_effective_unlearn_config()
KNOWN_CLIENTS: set = _get_known_clients()
DACM_TAU_SAFE: float = _INIT_CFG["dacm_tau_safe"]
DACM_ALPHA: float = _INIT_CFG["dacm_alpha"]
RECOVERY_EPOCHS: int = _INIT_CFG["dacm_recovery_epochs"]
RECOVERY_LR: float = _INIT_CFG["dacm_recovery_lr"]
UNLEARN_LR: float = _INIT_CFG["unlearn_lr"]
UNLEARN_STEPS: int = _INIT_CFG["unlearn_steps"]
USE_DP: bool = _INIT_CFG["use_dp"]
USE_QUANTIZATION: bool = _INIT_CFG["use_quantization"]
SUFFIX: str = _INIT_CFG["suffix"]


def _set_reproducible_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _print_banner(title: str) -> None:
    print("\n" + "=" * 66)
    print(f"  {title}")
    print("=" * 66)


def _count_classes(trainloader, client_id=None) -> dict:
    from dacm import get_client_class_counts
    return get_client_class_counts(client_id=client_id or "client", trainloader=trainloader)


def _load_state_dict_flexible(path: Path, device: torch.device) -> dict:
    loaded = torch.load(str(path), map_location=device)
    if isinstance(loaded, dict) and "state_dict" in loaded:
        return loaded["state_dict"]
    if isinstance(loaded, dict):
        return loaded
    raise ValueError(f"Unsupported checkpoint format at {path}")


def _collect_logits_and_labels(
    model: nn.Module,
    loaders: List[torch.utils.data.DataLoader],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    model.to(device)
    all_logits: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    with torch.no_grad():
        for loader in loaders:
            for images, labels in loader:
                logits = model(images.to(device))
                all_logits.append(logits.detach().cpu())
                all_labels.append(labels.detach().cpu())
    if not all_labels:
        raise ValueError("Cannot evaluate empty loader list.")
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def _evaluate_logits_detailed(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, Any]:
    """Compute aggregate, macro-F1, per-class metrics, loss, and confidence stats."""
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
    )

    losses = F.cross_entropy(logits, labels, reduction="none")
    probs = F.softmax(logits, dim=1)
    preds = logits.argmax(dim=1)

    y_true = labels.numpy()
    y_pred = preds.numpy()

    acc = float(accuracy_score(y_true, y_pred))
    prec_pos = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec_pos = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1_pos = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, cname in ((0, "NORMAL"), (1, "PNEUMONIA")):
        support = int(np.sum(y_true == idx))
        per_class[cname] = {
            "precision": float(precision_score(y_true, y_pred, pos_label=idx, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, pos_label=idx, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, pos_label=idx, zero_division=0)),
            "support": support,
        }

    true_probs = probs.gather(1, labels.view(-1, 1)).squeeze(1).numpy()
    clipped_probs = np.clip(probs.numpy(), 1e-12, 1.0)
    entropies = -np.sum(clipped_probs * np.log(clipped_probs), axis=1)
    loss_np = losses.numpy()

    return {
        "samples": int(len(y_true)),
        "accuracy": acc,
        "precision": prec_pos,
        "recall": rec_pos,
        "f1": f1_pos,
        "macro_f1": macro_f1,
        "loss": float(np.mean(loss_np)),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "confidence_stats": {
            "true_prob_mean": float(np.mean(true_probs)),
            "true_prob_median": float(np.median(true_probs)),
            "true_prob_std": float(np.std(true_probs)),
            "true_prob_min": float(np.min(true_probs)),
            "true_prob_max": float(np.max(true_probs)),
            "entropy_mean": float(np.mean(entropies)),
            "loss_median": float(np.median(loss_np)),
            "loss_std": float(np.std(loss_np)),
        },
        "_losses_np": loss_np,
        "_true_probs_np": true_probs,
    }


def _evaluate_model_detailed(
    model: nn.Module,
    loaders: List[torch.utils.data.DataLoader],
    device: torch.device,
) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]:
    logits, labels = _collect_logits_and_labels(model, loaders, device)
    metrics = _evaluate_logits_detailed(logits, labels)
    return metrics, logits, labels


def _evaluate_model_object(model, test_loaders: list, device) -> tuple:
    """Backward-compatible tuple evaluator: (acc, prec, rec, f1, confusion_matrix)."""
    metrics, _, _ = _evaluate_model_detailed(model, test_loaders, device)
    return (
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        np.array(metrics["confusion_matrix"]),
    )


def _compute_param_stats(state_a: dict, state_b: dict) -> Dict[str, float]:
    """Compute L2 norm, max abs diff, and cosine similarity between two state dicts."""
    sq_diff = 0.0
    max_abs = 0.0
    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for key in state_a:
        va = state_a[key].detach().float().cpu().view(-1)
        vb = state_b[key].detach().float().cpu().view(-1)
        diff = va - vb
        sq_diff += float(torch.dot(diff, diff).item())
        max_abs = max(max_abs, float(diff.abs().max().item()))
        dot += float(torch.dot(va, vb).item())
        norm_a_sq += float(torch.dot(va, va).item())
        norm_b_sq += float(torch.dot(vb, vb).item())
    denom = (norm_a_sq ** 0.5) * (norm_b_sq ** 0.5)
    cos_sim = (dot / denom) if denom > 1e-12 else 0.0
    return {
        "l2_distance": float(sq_diff ** 0.5),
        "max_abs_diff": float(max_abs),
        "cosine_similarity": float(cos_sim),
    }


def _compute_param_distance(state_a: dict, state_b: dict) -> float:
    return _compute_param_stats(state_a, state_b)["l2_distance"]


def _compare_logits(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
) -> Dict[str, Any]:
    diff = (logits_a - logits_b).abs()
    preds_a = logits_a.argmax(dim=1)
    preds_b = logits_b.argmax(dim=1)
    pa = torch.clamp(F.softmax(logits_a, dim=1), min=1e-12)
    pb = torch.clamp(F.softmax(logits_b, dim=1), min=1e-12)
    kl_ab = torch.sum(pa * (torch.log(pa) - torch.log(pb)), dim=1)
    kl_ba = torch.sum(pb * (torch.log(pb) - torch.log(pa)), dim=1)
    sym_kl = 0.5 * (kl_ab + kl_ba)
    return {
        "samples": int(logits_a.size(0)),
        "max_abs_logit_diff": float(diff.max().item()),
        "mean_abs_logit_diff": float(diff.mean().item()),
        "mean_sym_kl_prob": float(sym_kl.mean().item()),
        "label_flips": int((preds_a != preds_b).sum().item()),
    }


def _compute_mia_assessment(
    train_metrics: Dict[str, Any],
    test_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Threshold-free Membership Inference Audit comparing target train (members)
    vs target test (non-members) loss and true-class confidence distributions.
    """
    from sklearn.metrics import roc_auc_score

    tr_losses = train_metrics["_losses_np"]
    te_losses = test_metrics["_losses_np"]
    tr_probs = train_metrics["_true_probs_np"]
    te_probs = test_metrics["_true_probs_np"]

    y_member = np.concatenate([np.ones(len(tr_losses)), np.zeros(len(te_losses))])
    loss_scores = np.concatenate([-tr_losses, -te_losses])
    conf_scores = np.concatenate([tr_probs, te_probs])

    loss_auc = float(roc_auc_score(y_member, loss_scores)) if len(np.unique(y_member)) == 2 else None
    conf_auc = float(roc_auc_score(y_member, conf_scores)) if len(np.unique(y_member)) == 2 else None

    return {
        "target_train_loss_mean": float(np.mean(tr_losses)),
        "target_test_loss_mean": float(np.mean(te_losses)),
        "train_test_loss_gap": float(np.mean(te_losses) - np.mean(tr_losses)),
        "target_train_true_prob_mean": float(np.mean(tr_probs)),
        "target_test_true_prob_mean": float(np.mean(te_probs)),
        "train_test_conf_gap": float(np.mean(tr_probs) - np.mean(te_probs)),
        "mia_loss_roc_auc": loss_auc,
        "mia_confidence_roc_auc": conf_auc,
        "limitation_note": (
            "Loss/confidence MIA AUC near 0.50 indicates indistinguishable train vs test "
            "confidence on target samples, but is an empirical audit rather than a formal "
            "(epsilon, delta)-deletion proof and can be influenced by unknown NORMAL patient IDs."
        ),
    }


def _strip_private_arrays(metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


def _print_eval_results(label: str, metrics: Dict[str, Any]) -> None:
    pc_n = metrics["per_class"]["NORMAL"]
    pc_p = metrics["per_class"]["PNEUMONIA"]
    print(f"\n  {'─' * 58}")
    print(f"  {label}")
    print(f"  {'─' * 58}")
    print(f"  Samples    : {metrics['samples']} | Loss: {metrics['loss']:.4f}")
    print(f"  Accuracy   : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(
        f"  PNEUMONIA  : Prec={metrics['precision']:.4f}  Rec={metrics['recall']:.4f}  "
        f"F1={metrics['f1']:.4f}  (n={pc_p['support']})"
    )
    print(
        f"  NORMAL     : Prec={pc_n['precision']:.4f}  Rec={pc_n['recall']:.4f}  "
        f"F1={pc_n['f1']:.4f}  (n={pc_n['support']})"
    )
    print(f"  Macro F1   : {metrics['macro_f1']:.4f}")
    print(f"  Confusion Matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}")


def train_retrained_reference_model(
    surviving_clients: Optional[List[str]] = None,
    excluded_client: str = "Hospital_B",
    rounds: int = 10,
    local_epochs: int = 2,
    lr: float = 1e-3,
    batch_size: int = 32,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
    save_path: Optional[Path] = None,
    surviving_loaders: Optional[Dict[str, torch.utils.data.DataLoader]] = None,
) -> ChestCNN:
    """
    Train an independent reference ChestCNN from scratch using ONLY surviving clients
    (strictly excluding ``excluded_client`` data) via sample-weighted FedAvg.

    Intended for gold-standard comparison against unlearned + DACM-recovered models.
    Does NOT touch any target-client data.
    """
    from dacm import discover_clients, fedavg_aggregate
    from utils import load_partitions

    if seed is not None:
        _set_reproducible_seeds(seed)
    if device is None:
        device = get_device()

    if surviving_clients is None:
        surviving_clients = discover_clients(excluded_clients=[excluded_client])
    if excluded_client in surviving_clients:
        raise ValueError(f"Excluded client {excluded_client!r} cannot appear in surviving_clients.")
    if not surviving_clients:
        raise ValueError("No surviving clients provided for reference retraining.")

    if surviving_loaders is None:
        surviving_loaders = {}
        for cid in sorted(surviving_clients):
            tr, _, _ = load_partitions(client_id=cid, batch_size=batch_size, train_augment=True)
            surviving_loaders[cid] = tr

    global_model = ChestCNN().to(device)
    criterion = nn.CrossEntropyLoss()

    for r in range(1, rounds + 1):
        local_updates = []
        for cid in sorted(surviving_clients):
            loader = surviving_loaders[cid]
            local_m = copy.deepcopy(global_model).to(device)
            local_m.train()
            optimizer = torch.optim.Adam(local_m.parameters(), lr=lr)
            n_samples = 0
            for epoch in range(local_epochs):
                for images, labels in loader:
                    images, labels = images.to(device), labels.to(device)
                    optimizer.zero_grad()
                    loss = criterion(local_m(images), labels)
                    loss.backward()
                    optimizer.step()
                    if epoch == 0:
                        n_samples += int(labels.size(0))
            local_updates.append((local_m, n_samples))
        global_model = fedavg_aggregate(local_updates, global_model, device=device)
        print(f"  [Reference A+C] Round {r}/{rounds} aggregated ({len(local_updates)} surviving clients)")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(global_model.state_dict(), str(save_path))
        print(f"  [Reference A+C] Saved reference checkpoint -> {save_path}")

    return global_model


def _is_single_class_collapse(metrics: Dict[str, Any]) -> bool:
    pc = metrics.get("per_class", {})
    n_rec = float(pc.get("NORMAL", {}).get("recall", 0.0))
    p_rec = float(pc.get("PNEUMONIA", {}).get("recall", 0.0))
    return n_rec == 0.0 or p_rec == 0.0


def _run_dacm_recovery(
    unlearned_model: ChestCNN,
    surviving_trainloaders: dict,
    dacm_weight_tensor: torch.Tensor,
    device: torch.device,
    cfg: Dict[str, Any],
    concurrent: bool = True,
    max_workers: Optional[int] = None,
    surviving_valloaders: Optional[dict] = None,
) -> Tuple[ChestCNN, Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """
    Delegate DACM local recovery and FedAvg aggregation to dacm.py.

    When ``surviving_valloaders`` are supplied (strictly A+C), synchronizes via
    FedAvg after every recovery epoch, monitors pooled A+C validation accuracy,
    loss, macro F1, NORMAL recall, PNEUMONIA recall, and single-class collapse,
    and selects the best non-collapsed checkpoint strictly on A+C validation.
    """
    from dacm import train_concurrent_recovery, fedavg_aggregate

    _print_banner("STEP 4 — DACM Federated Recovery Training")
    print("[DACM] Recovery configuration:")
    print(f"  DACM_RECOVERY_EPOCHS    = {cfg['dacm_recovery_epochs']}")
    print(f"  DACM_RECOVERY_LR        = {cfg['dacm_recovery_lr']}")
    print(f"  DACM_WEIGHT_DECAY       = {cfg['dacm_weight_decay']}")
    print(f"  DACM_RECOVERY_OPTIMIZER = {cfg['dacm_recovery_optimizer']}")
    print(f"  DACM_USE_DP             = {cfg['dacm_use_dp']}")
    print(
        f"  Loss weights            : "
        f"[NORMAL={float(dacm_weight_tensor[0]):.4f}, PNEUMONIA={float(dacm_weight_tensor[1]):.4f}]"
    )
    print("  Aggregation             : Sample-weighted FedAvg (n_samples counted once per client)")

    client_ids = sorted(surviving_trainloaders.keys())
    if surviving_valloaders is None:
        local_models_with_sizes, client_stats = train_concurrent_recovery(
            unlearned_model=unlearned_model,
            surviving_loaders=surviving_trainloaders,
            dacm_weights=dacm_weight_tensor,
            epochs=cfg["dacm_recovery_epochs"],
            lr=cfg["dacm_recovery_lr"],
            device=device,
            client_ids=client_ids,
            concurrent=concurrent,
            max_workers=max_workers,
            weight_decay=cfg["dacm_weight_decay"],
            optimizer_name=cfg["dacm_recovery_optimizer"],
            use_dp=cfg["dacm_use_dp"],
            dp_noise_multiplier=cfg["dp_noise_multiplier"],
            dp_max_grad_norm=cfg["dp_max_grad_norm"],
            dp_delta=cfg["dp_delta"],
            dp_accountant=cfg["dp_accountant"],
            return_stats=True,
        )
        aggregated_model = fedavg_aggregate(local_models_with_sizes, unlearned_model, device=device)
        return aggregated_model, client_stats, {
            "epoch_history": [],
            "selected_epoch": int(cfg["dacm_recovery_epochs"]),
            "selection_criterion": "final_epoch_no_val",
            "recovery_collapsed": False,
            "last_model_state": copy.deepcopy(aggregated_model.state_dict()),
        }

    val_loader_list = [surviving_valloaders[cid] for cid in client_ids if cid in surviving_valloaders]
    current_model = copy.deepcopy(unlearned_model).to(device)
    unlearned_snapshot = copy.deepcopy(unlearned_model.state_dict())

    epoch_history: List[Dict[str, Any]] = []
    aggregated_stats: Dict[str, Dict[str, Any]] = {}
    best_non_collapsed: Optional[Tuple[Tuple[float, float], int, Dict[str, torch.Tensor]]] = None
    last_state: Dict[str, torch.Tensor] = copy.deepcopy(current_model.state_dict())

    for ep in range(1, cfg["dacm_recovery_epochs"] + 1):
        local_models_with_sizes, ep_client_stats = train_concurrent_recovery(
            unlearned_model=current_model,
            surviving_loaders=surviving_trainloaders,
            dacm_weights=dacm_weight_tensor,
            epochs=1,
            lr=cfg["dacm_recovery_lr"],
            device=device,
            client_ids=client_ids,
            concurrent=concurrent,
            max_workers=max_workers,
            weight_decay=cfg["dacm_weight_decay"],
            optimizer_name=cfg["dacm_recovery_optimizer"],
            use_dp=cfg["dacm_use_dp"],
            dp_noise_multiplier=cfg["dp_noise_multiplier"],
            dp_max_grad_norm=cfg["dp_max_grad_norm"],
            dp_delta=cfg["dp_delta"],
            dp_accountant=cfg["dp_accountant"],
            return_stats=True,
        )
        current_model = fedavg_aggregate(local_models_with_sizes, current_model, device=device)
        for p_name, p_tensor in current_model.state_dict().items():
            if not torch.all(torch.isfinite(p_tensor)):
                raise RuntimeError(f"Non-finite parameter {p_name!r} after DACM recovery epoch {ep}.")

        # Track per-client losses across epochs cleanly
        for cid, cst in ep_client_stats.items():
            if cid not in aggregated_stats:
                aggregated_stats[cid] = copy.deepcopy(cst)
                aggregated_stats[cid]["epochs"] = 0
                aggregated_stats[cid]["epoch_losses"] = []
                aggregated_stats[cid]["optimizer_steps"] = 0
                aggregated_stats[cid]["batches"] = 0
            aggregated_stats[cid]["epochs"] += 1
            aggregated_stats[cid]["epoch_losses"].extend(cst.get("epoch_losses", []))
            aggregated_stats[cid]["optimizer_steps"] += int(cst.get("optimizer_steps", 0))
            aggregated_stats[cid]["batches"] += int(cst.get("batches", 0))
            if cst.get("dp_verified"):
                aggregated_stats[cid]["dp_active"] = True
                aggregated_stats[cid]["dp_verified"] = True
                aggregated_stats[cid]["epsilon"] = cst.get("epsilon")

        val_m, _, _ = _evaluate_model_detailed(current_model, val_loader_list, device)
        val_clean = _strip_private_arrays(val_m)
        n_rec = float(val_clean["per_class"]["NORMAL"]["recall"])
        p_rec = float(val_clean["per_class"]["PNEUMONIA"]["recall"])
        collapsed = _is_single_class_collapse(val_clean)
        cur_state = copy.deepcopy(current_model.state_dict())
        last_state = cur_state
        l2_from_unl = _compute_param_distance(unlearned_snapshot, cur_state)

        rec_entry = {
            "epoch": ep,
            "val_samples_AC": int(val_clean["samples"]),
            "val_loss_AC": float(val_clean["loss"]),
            "val_accuracy_AC": float(val_clean["accuracy"]),
            "val_macro_f1_AC": float(val_clean["macro_f1"]),
            "val_normal_recall_AC": n_rec,
            "val_pneumonia_recall_AC": p_rec,
            "val_confusion_matrix_AC": val_clean["confusion_matrix"],
            "single_class_collapse": collapsed,
            "param_l2_from_unlearned": float(l2_from_unl),
            "client_epoch_losses": {
                cid: float(ep_client_stats[cid]["epoch_losses"][-1])
                for cid in client_ids
                if ep_client_stats[cid].get("epoch_losses")
            },
        }
        epoch_history.append(rec_entry)

        if not collapsed:
            score = (float(val_clean["macro_f1"]), -float(val_clean["loss"]))
            if best_non_collapsed is None or score > best_non_collapsed[0]:
                best_non_collapsed = (score, ep, copy.deepcopy(cur_state))

        collapse_tag = " [COLLAPSE]" if collapsed else ""
        print(
            f"  [DACM Val A+C] Epoch {ep}/{cfg['dacm_recovery_epochs']} | "
            f"Loss={val_clean['loss']:.4f} | Acc={val_clean['accuracy']*100:.2f}% | "
            f"MacroF1={val_clean['macro_f1']:.4f} | Rec(N/P)={n_rec:.3f}/{p_rec:.3f} | "
            f"L2_from_unl={l2_from_unl:.4f}{collapse_tag}"
        )

    if best_non_collapsed is not None:
        _, selected_epoch, selected_state = best_non_collapsed
        best_model = ChestCNN().to(device)
        best_model.load_state_dict(selected_state, strict=True)
        recovery_collapsed = False
        print(f"\n[DACM] Selected best non-collapsed checkpoint from Epoch {selected_epoch} (strictly A+C validation).")
    else:
        selected_epoch = int(cfg["dacm_recovery_epochs"])
        best_model = current_model
        recovery_collapsed = True
        print("\n[DACM WARNING] All recovery epochs exhibited single-class collapse on A+C validation; using final epoch.")

    return best_model, aggregated_stats, {
        "epoch_history": epoch_history,
        "selected_epoch": selected_epoch,
        "selection_criterion": "max_macro_f1_min_val_loss_non_collapsed_AC",
        "recovery_collapsed": recovery_collapsed,
        "last_model_state": last_state,
    }


def _resolve_experiment_dirs(run_id: Optional[str]) -> Tuple[str, Path, Path]:
    if not run_id:
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        run_id = f"unlearn_{ts}_{uuid.uuid4().hex[:6]}"
    if run_id in (".", "..") or Path(run_id).name != run_id:
        raise ValueError(f"UNLEARN_RUN_ID must be a single path component: {run_id!r}")
    res_dir = RESULTS_DIR / "unlearn_runs" / run_id
    mod_dir = MODELS_DIR / "unlearn_runs" / run_id
    if res_dir.exists() or mod_dir.exists():
        raise FileExistsError(
            f"Unlearning run ID {run_id!r} already exists; choose a new UNLEARN_RUN_ID to preserve prior results."
        )
    res_dir.mkdir(parents=True, exist_ok=False)
    mod_dir.mkdir(parents=True, exist_ok=False)
    return run_id, res_dir, mod_dir


def run_unlearn_workflow(
    target_client: str,
    suffix: Optional[str] = None,
    active_clients: Optional[set[str]] = None,
    reference_model_path: Optional[str] = None,
    run_id: Optional[str] = None,
    global_model_override: Optional[str] = None,
    results_base_dir: Optional[Path] = None,
    models_base_dir: Optional[Path] = None,
    eval_split: Optional[str] = None,
    stop_on_collapse: Optional[bool] = None,
) -> bool:
    """
    Execute post-approval unlearning, generalized DACM recovery, forgetting audit,
    and isolated experiment persistence.
    """
    from utils import load_partitions, inspect_partition_patient_leakage
    from unlearn_baseline import execute_baseline_unlearning
    from dacm import audit_dacm_distribution

    cfg = get_effective_unlearn_config()
    effective_eval_split = (eval_split or cfg["eval_split"]).strip().lower()
    if effective_eval_split not in ("test", "validation"):
        raise ValueError(f"eval_split must be 'test' or 'validation', got {effective_eval_split!r}")
    cfg["eval_split"] = effective_eval_split
    effective_stop_on_collapse = cfg["stop_on_collapse"] if stop_on_collapse is None else bool(stop_on_collapse)
    cfg["stop_on_collapse"] = effective_stop_on_collapse
    _set_reproducible_seeds(cfg["experiment_seed"])

    effective_suffix = suffix or cfg["suffix"]
    if active_clients is None:
        active_clients = set(KNOWN_CLIENTS)

    device = get_device()
    global_model_path = Path(global_model_override) if global_model_override else (
        MODELS_DIR / f"global_model_{effective_suffix}.pth"
    )

    if not global_model_path.exists():
        print(f"[ERROR] Global model not found: {global_model_path}")
        print("[ERROR] Run FL training first.")
        return False

    # Prepare non-overwriting experiment directories
    chosen_run_id = run_id or cfg["unlearn_run_id"]
    if results_base_dir is not None and models_base_dir is not None:
        if not chosen_run_id:
            chosen_run_id = f"unlearn_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        exp_results_dir = Path(results_base_dir) / chosen_run_id
        exp_models_dir = Path(models_base_dir) / chosen_run_id
        if exp_results_dir.exists() or exp_models_dir.exists():
            raise FileExistsError(f"Unlearning run ID {chosen_run_id!r} already exists.")
        exp_results_dir.mkdir(parents=True, exist_ok=False)
        exp_models_dir.mkdir(parents=True, exist_ok=False)
    else:
        chosen_run_id, exp_results_dir, exp_models_dir = _resolve_experiment_dirs(chosen_run_id)

    _print_banner(f"UNLEARNING WORKFLOW [{chosen_run_id}] — Target: {target_client}")
    print(f"[UNLEARNING] Suffix         : {effective_suffix}")
    print(f"[UNLEARNING] Global model   : {global_model_path}")
    print(f"[UNLEARNING] Device         : {device}")
    print(f"[UNLEARNING] Active clients : {sorted(active_clients)}")
    print(f"[UNLEARNING] UNLEARN_LR     : {cfg['unlearn_lr']} | UNLEARN_STEPS={cfg['unlearn_steps']} | CLIP={cfg['unlearn_max_grad_norm']}")
    print(f"[UNLEARNING] Eval split     : {effective_eval_split} (test_loaders_blocked={effective_eval_split == 'validation'})")
    print(f"[UNLEARNING] Results dir    : {exp_results_dir}")

    t_workflow_start = time.perf_counter()

    # Load Stage 1 (Original) model and save isolated copy
    global_model = ChestCNN().to(device)
    global_model.load_state_dict(_load_state_dict_flexible(global_model_path, device))
    global_model_state_snapshot = copy.deepcopy(global_model.state_dict())
    torch.save(global_model_state_snapshot, str(exp_models_dir / "original_model.pth"))

    # ------------------------------------------------------------------
    # STEP 1 — Load data partitions & run patient-leakage verification
    # ------------------------------------------------------------------
    _print_banner("STEP 1 — Loading Partitions & Checking Patient Independence")

    split_reports: Dict[str, Any] = {}
    try:
        target_trainloader, target_valloader, target_testloader, _ = load_partitions(
            client_id=target_client,
            return_val=True,
            split_seed=cfg["split_seed"],
            train_ratio=cfg["train_ratio"],
            val_ratio=cfg["validation_ratio"],
            test_ratio=cfg["test_ratio"],
            train_augment=True,
        )
        split_reports[target_client] = inspect_partition_patient_leakage(
            target_trainloader, target_valloader, target_testloader, hospital_name=target_client
        )
    except Exception as exc:
        print(f"[ERROR] Could not load data for {target_client}: {exc}")
        return False

    surviving_clients = sorted(active_clients - {target_client})
    if not surviving_clients:
        print("[ERROR] No surviving clients. Aborting.")
        return False

    surviving_counts: Dict[str, dict] = {}
    surviving_trainloaders: Dict[str, Any] = {}
    surviving_valloaders: Dict[str, Any] = {}
    surviving_testloaders: List[Any] = []
    surviving_testloaders_by_client: Dict[str, Any] = {}

    for cid in surviving_clients:
        try:
            tr, va, te, _ = load_partitions(
                client_id=cid,
                return_val=True,
                split_seed=cfg["split_seed"],
                train_ratio=cfg["train_ratio"],
                val_ratio=cfg["validation_ratio"],
                test_ratio=cfg["test_ratio"],
                train_augment=True,
            )
            split_reports[cid] = inspect_partition_patient_leakage(tr, va, te, hospital_name=cid)
            counts = _count_classes(tr, client_id=cid)
            surviving_counts[cid] = counts
            surviving_trainloaders[cid] = tr
            surviving_valloaders[cid] = va
            surviving_testloaders.append(te)
            surviving_testloaders_by_client[cid] = te
        except Exception as exc:
            print(f"[WARNING] Could not load {cid}: {exc}. Skipping.")

    if not surviving_counts:
        print("[ERROR] No surviving client data available. Aborting.")
        return False

    # Deterministic (no-augment) evaluation loader on target train samples for MIA audit
    target_train_eval_loader, _, _, _ = load_partitions(
        client_id=target_client,
        return_val=True,
        split_seed=cfg["split_seed"],
        train_ratio=cfg["train_ratio"],
        val_ratio=cfg["validation_ratio"],
        test_ratio=cfg["test_ratio"],
        train_augment=False,
    )

    # Select evaluation split and drop references to held-out test loaders in validation-only mode
    if effective_eval_split == "validation":
        surviving_eval_loaders = [surviving_valloaders[cid] for cid in surviving_clients if cid in surviving_valloaders]
        surviving_eval_loaders_by_client = surviving_valloaders
        target_eval_loader = target_valloader
        target_testloader = None
        surviving_testloaders = None
        surviving_testloaders_by_client = None
    else:
        surviving_eval_loaders = surviving_testloaders
        surviving_eval_loaders_by_client = surviving_testloaders_by_client
        target_eval_loader = target_testloader

    # ------------------------------------------------------------------
    # STAGE 1 — Original Global Model Evaluation
    # ------------------------------------------------------------------
    _print_banner(f"STAGE 1 — Original Global Model Evaluation ({effective_eval_split})")
    orig_surv_m, orig_surv_logits, _ = _evaluate_model_detailed(global_model, surviving_eval_loaders, device)
    orig_tgt_m, orig_tgt_logits, _ = _evaluate_model_detailed(global_model, [target_eval_loader], device)
    orig_tgt_tr_m, _, _ = _evaluate_model_detailed(global_model, [target_train_eval_loader], device)
    orig_per_hosp = {
        cid: _strip_private_arrays(_evaluate_model_detailed(global_model, [ld], device)[0])
        for cid, ld in surviving_eval_loaders_by_client.items()
    }
    _print_eval_results(f"Stage 1 (Original, {effective_eval_split}) on SURVIVING {surviving_clients}", orig_surv_m)
    _print_eval_results(f"Stage 1 (Original, {effective_eval_split}) on TARGET [{target_client}]", orig_tgt_m)

    # ------------------------------------------------------------------
    # STEP 2 — Gradient Ascent Unlearning
    # ------------------------------------------------------------------
    _print_banner("STEP 2 — Gradient Ascent Unlearning")
    t_unlearn_start = time.perf_counter()
    unlearn_stats: Dict[str, Any] = {}
    try:
        unlearned_model, unlearn_stats = execute_baseline_unlearning(
            global_model_path=str(global_model_path),
            target_loader=target_trainloader,
            target_client=target_client,
            surviving_loaders=[],
            lr=cfg["unlearn_lr"],
            unlearn_epochs=cfg["unlearn_steps"],
            finetune_epochs=0,
            max_grad_norm=cfg["unlearn_max_grad_norm"],
            return_stats=True,
        )
    except Exception as exc:
        print(f"[ERROR] Unlearning failed: {exc}")
        import traceback
        traceback.print_exc()
        return False
    t_unlearn_sec = time.perf_counter() - t_unlearn_start

    unlearned_state = copy.deepcopy(unlearned_model.state_dict())
    torch.save(unlearned_state, str(exp_models_dir / "unlearned_model.pth"))
    if cfg["save_legacy_checkpoints"]:
        torch.save(unlearned_state, str(MODELS_DIR / f"unlearned_{target_client}_{effective_suffix}.pth"))

    # STAGE 2 Evaluation
    _print_banner(f"STAGE 2 — Post-Unlearning Evaluation ({effective_eval_split})")
    unl_surv_m, unl_surv_logits, _ = _evaluate_model_detailed(unlearned_model, surviving_eval_loaders, device)
    unl_tgt_m, unl_tgt_logits, _ = _evaluate_model_detailed(unlearned_model, [target_eval_loader], device)
    unl_tgt_tr_m, _, _ = _evaluate_model_detailed(unlearned_model, [target_train_eval_loader], device)
    unl_per_hosp = {
        cid: _strip_private_arrays(_evaluate_model_detailed(unlearned_model, [ld], device)[0])
        for cid, ld in surviving_eval_loaders_by_client.items()
    }
    _print_eval_results(f"Stage 2 (Unlearned, {effective_eval_split}) on SURVIVING {surviving_clients}", unl_surv_m)
    _print_eval_results(f"Stage 2 (Unlearned, {effective_eval_split}) on TARGET [{target_client}]", unl_tgt_m)

    if effective_stop_on_collapse and (_is_single_class_collapse(unl_surv_m) or _is_single_class_collapse(unl_tgt_m)):
        msg = (
            f"Single-class prediction collapse detected after unlearning on {effective_eval_split} "
            f"(surv_collapse={_is_single_class_collapse(unl_surv_m)}, target_collapse={_is_single_class_collapse(unl_tgt_m)}). Stopping immediately."
        )
        print(f"[ERROR] {msg}")
        with open(exp_results_dir / "collapse_abort.json", "w", encoding="utf-8") as f:
            json.dump({"stage": "unlearned", "message": msg}, f, indent=2)
        return False

    active_clients.discard(target_client)

    # ------------------------------------------------------------------
    # STEP 3 — Generalized DACM Distribution Audit
    # ------------------------------------------------------------------
    _print_banner("STEP 3 — Generalized DACM Distribution Audit")
    dacm_audit = audit_dacm_distribution(
        surviving_counts=surviving_counts,
        tau_safe=cfg["dacm_tau_safe"],
        alpha=cfg["dacm_alpha"],
        max_weight=cfg["dacm_max_weight"],
    )
    dacm_weight_tensor = dacm_audit["weights"]

    # ------------------------------------------------------------------
    # STEP 4 — DACM Recovery (ONLY surviving clients' train data)
    # ------------------------------------------------------------------
    t_rec_start = time.perf_counter()
    recovery_stats: Dict[str, Dict[str, Any]] = {}
    recovery_meta: Dict[str, Any] = {
        "epoch_history": [],
        "selected_epoch": 0,
        "selection_criterion": "skipped_no_shortage",
        "recovery_collapsed": False,
        "last_model_state": None,
    }
    if dacm_audit["shortage_detected"]:
        try:
            recovered_model, recovery_stats, recovery_meta = _run_dacm_recovery(
                unlearned_model=unlearned_model,
                surviving_trainloaders=surviving_trainloaders,
                dacm_weight_tensor=dacm_weight_tensor,
                device=device,
                cfg=cfg,
                surviving_valloaders=surviving_valloaders,
            )
        except Exception as exc:
            print(f"\n[ERROR] Federated recovery training failed: {exc}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print("\n[DACM] No shortage below tau_safe detected; skipping weighted recovery step.")
        recovered_model = copy.deepcopy(unlearned_model)
    t_rec_sec = time.perf_counter() - t_rec_start

    recovered_state = copy.deepcopy(recovered_model.state_dict())
    torch.save(recovered_state, str(exp_models_dir / "dacm_recovered_model.pth"))
    torch.save(recovered_state, str(exp_models_dir / "best_dacm_recovered_model.pth"))
    if recovery_meta.get("last_model_state") is not None:
        torch.save(recovery_meta["last_model_state"], str(exp_models_dir / "last_dacm_recovered_model.pth"))
    if cfg["save_legacy_checkpoints"]:
        torch.save(recovered_state, str(MODELS_DIR / f"dacm_recovered_{target_client}_{effective_suffix}.pth"))

    # STAGE 3 Evaluation (Surviving AND Target!)
    _print_banner(f"STAGE 3 — Post-DACM Recovery Evaluation (Surviving + Target, {effective_eval_split})")
    rec_surv_m, rec_surv_logits, _ = _evaluate_model_detailed(recovered_model, surviving_eval_loaders, device)
    rec_tgt_m, rec_tgt_logits, _ = _evaluate_model_detailed(recovered_model, [target_eval_loader], device)
    rec_tgt_tr_m, _, _ = _evaluate_model_detailed(recovered_model, [target_train_eval_loader], device)
    rec_per_hosp = {
        cid: _strip_private_arrays(_evaluate_model_detailed(recovered_model, [ld], device)[0])
        for cid, ld in surviving_eval_loaders_by_client.items()
    }
    _print_eval_results(f"Stage 3 (DACM-Recovered, {effective_eval_split}) on SURVIVING {surviving_clients}", rec_surv_m)
    _print_eval_results(f"Stage 3 (DACM-Recovered, {effective_eval_split}) on TARGET [{target_client}]", rec_tgt_m)

    if effective_stop_on_collapse and (
        recovery_meta.get("recovery_collapsed")
        or _is_single_class_collapse(rec_surv_m)
        or _is_single_class_collapse(rec_tgt_m)
    ):
        msg = (
            f"Single-class prediction collapse detected after DACM recovery on {effective_eval_split}. Stopping immediately."
        )
        print(f"[ERROR] {msg}")
        with open(exp_results_dir / "collapse_abort.json", "w", encoding="utf-8") as f:
            json.dump({"stage": "dacm_recovered", "message": msg}, f, indent=2)
        return False

    # ------------------------------------------------------------------
    # Optional STAGE 4 — Retrained Reference Model (A+C only)
    # ------------------------------------------------------------------
    ref_path_str = reference_model_path or cfg["retrained_ref_model_path"]
    stage_results = [
        ("original", orig_surv_m, orig_tgt_m, orig_tgt_tr_m, orig_per_hosp),
        ("unlearned", unl_surv_m, unl_tgt_m, unl_tgt_tr_m, unl_per_hosp),
        ("dacm_recovered", rec_surv_m, rec_tgt_m, rec_tgt_tr_m, rec_per_hosp),
    ]
    ref_state = None
    ref_surv_logits = None
    ref_tgt_logits = None
    if ref_path_str and Path(ref_path_str).exists():
        _print_banner(f"STAGE 4 — Retrained Reference Model ({ref_path_str})")
        ref_model = ChestCNN().to(device)
        ref_state = _load_state_dict_flexible(Path(ref_path_str), device)
        ref_model.load_state_dict(ref_state)
        torch.save(ref_state, str(exp_models_dir / "reference_model.pth"))

        ref_surv_m, ref_surv_logits, _ = _evaluate_model_detailed(ref_model, surviving_eval_loaders, device)
        ref_tgt_m, ref_tgt_logits, _ = _evaluate_model_detailed(ref_model, [target_eval_loader], device)
        ref_tgt_tr_m, _, _ = _evaluate_model_detailed(ref_model, [target_train_eval_loader], device)
        ref_per_hosp = {
            cid: _strip_private_arrays(_evaluate_model_detailed(ref_model, [ld], device)[0])
            for cid, ld in surviving_eval_loaders_by_client.items()
        }
        _print_eval_results(f"Stage 4 (Retrained Ref, {effective_eval_split}) on SURVIVING {surviving_clients}", ref_surv_m)
        _print_eval_results(f"Stage 4 (Retrained Ref, {effective_eval_split}) on TARGET [{target_client}]", ref_tgt_m)
        stage_results.append(("retrained_reference", ref_surv_m, ref_tgt_m, ref_tgt_tr_m, ref_per_hosp))

    # ------------------------------------------------------------------
    # Parameter Distances, Logit Comparisons, and Forgetting Assessment
    # ------------------------------------------------------------------
    param_distances = {
        "original_vs_unlearned": _compute_param_stats(global_model_state_snapshot, unlearned_state),
        "unlearned_vs_recovered": _compute_param_stats(unlearned_state, recovered_state),
        "original_vs_recovered": _compute_param_stats(global_model_state_snapshot, recovered_state),
    }
    logit_comparison = {
        "eval_split": effective_eval_split,
        "surviving_test": {
            "original_vs_unlearned": _compare_logits(orig_surv_logits, unl_surv_logits),
            "unlearned_vs_recovered": _compare_logits(unl_surv_logits, rec_surv_logits),
            "original_vs_recovered": _compare_logits(orig_surv_logits, rec_surv_logits),
        },
        "target_test": {
            "original_vs_unlearned": _compare_logits(orig_tgt_logits, unl_tgt_logits),
            "unlearned_vs_recovered": _compare_logits(unl_tgt_logits, rec_tgt_logits),
            "original_vs_recovered": _compare_logits(orig_tgt_logits, rec_tgt_logits),
        },
    }
    if ref_state is not None and ref_surv_logits is not None and ref_tgt_logits is not None:
        param_distances["unlearned_vs_reference"] = _compute_param_stats(unlearned_state, ref_state)
        param_distances["recovered_vs_reference"] = _compute_param_stats(recovered_state, ref_state)
        param_distances["original_vs_reference"] = _compute_param_stats(global_model_state_snapshot, ref_state)
        logit_comparison["surviving_test"]["unlearned_vs_reference"] = _compare_logits(unl_surv_logits, ref_surv_logits)
        logit_comparison["surviving_test"]["recovered_vs_reference"] = _compare_logits(rec_surv_logits, ref_surv_logits)
        logit_comparison["surviving_test"]["original_vs_reference"] = _compare_logits(orig_surv_logits, ref_surv_logits)
        logit_comparison["target_test"]["unlearned_vs_reference"] = _compare_logits(unl_tgt_logits, ref_tgt_logits)
        logit_comparison["target_test"]["recovered_vs_reference"] = _compare_logits(rec_tgt_logits, ref_tgt_logits)
        logit_comparison["target_test"]["original_vs_reference"] = _compare_logits(orig_tgt_logits, ref_tgt_logits)

    forgetting_assessment = {
        stage_name: {
            "target_test_metrics": _strip_private_arrays(tgt_m),
            "target_train_confidence_stats": tgt_tr_m["confidence_stats"],
            "target_test_confidence_stats": tgt_m["confidence_stats"],
            "mia_audit": _compute_mia_assessment(tgt_tr_m, tgt_m),
        }
        for stage_name, _, tgt_m, tgt_tr_m, _ in stage_results
    }

    privacy_summary = {
        "fl_training_use_dp_flag": cfg["use_dp"],
        "gradient_ascent_unlearning_is_dp": False,
        "dacm_recovery_dp_requested": cfg["dacm_use_dp"],
        "dacm_recovery_dp_verified": bool(recovery_stats) and all(
            s.get("dp_verified", False) for s in recovery_stats.values()
        ),
        "composition_note": (
            "Gradient-ascent unlearning is NOT differentially private. "
            "End-to-end (epsilon, delta) privacy across unlearning + recovery cannot be claimed; "
            "DP accounting below reflects DACM recovery only when DACM_USE_DP=1."
        ),
        "per_client_recovery_stats": recovery_stats,
    }

    # ------------------------------------------------------------------
    # Persist Structured Artifacts (CSV & JSON)
    # ------------------------------------------------------------------
    with open(exp_results_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "run_id": chosen_run_id,
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "target_client": target_client,
                "surviving_clients": surviving_clients,
                "global_model_source": str(global_model_path),
                "config": cfg,
                "dacm_audit": {
                    k: (v.tolist() if isinstance(v, torch.Tensor) else v)
                    for k, v in dacm_audit.items()
                },
            },
            f,
            indent=2,
        )

    with open(exp_results_dir / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(split_reports, f, indent=2)

    overlap_report = {
        cid: {
            "identifiable_patient_overlaps": rep["identifiable_patient_overlaps"],
            "total_identifiable_patients": rep["total_identifiable_patients"],
            "total_unknown_patient_samples": rep["total_unknown_patient_samples"],
            "full_patient_independence_verified": rep["full_patient_independence_verified"],
        }
        for cid, rep in split_reports.items()
    }
    with open(exp_results_dir / "patient_overlap_report.json", "w", encoding="utf-8") as f:
        json.dump(overlap_report, f, indent=2)

    with open(exp_results_dir / "stage_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "stage", "cohort", "samples", "loss", "accuracy",
            "precision_pneumonia", "recall_pneumonia", "f1_pneumonia", "macro_f1",
        ])
        for stage_name, surv_m, tgt_m, _, per_hosp in stage_results:
            for cohort_label, m in [("surviving_pooled", surv_m), ("target_" + target_client, tgt_m)]:
                writer.writerow([
                    stage_name, cohort_label, m["samples"], m["loss"], m["accuracy"],
                    m["precision"], m["recall"], m["f1"], m["macro_f1"],
                ])
            for cid, hm in per_hosp.items():
                writer.writerow([
                    stage_name, f"surviving_{cid}", hm["samples"], hm["loss"], hm["accuracy"],
                    hm["precision"], hm["recall"], hm["f1"], hm["macro_f1"],
                ])

    with open(exp_results_dir / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["stage", "cohort", "class_name", "precision", "recall", "f1", "support"])
        for stage_name, surv_m, tgt_m, _, per_hosp in stage_results:
            cohort_pairs = [("surviving_pooled", surv_m), ("target_" + target_client, tgt_m)] + [
                (f"surviving_{cid}", hm) for cid, hm in per_hosp.items()
            ]
            for cohort_label, m in cohort_pairs:
                for cname in ("NORMAL", "PNEUMONIA"):
                    pc = m["per_class"][cname]
                    writer.writerow([
                        stage_name, cohort_label, cname,
                        pc["precision"], pc["recall"], pc["f1"], pc["support"],
                    ])

    confusion_matrices = {
        stage_name: {
            "surviving_pooled": surv_m["confusion_matrix"],
            f"target_{target_client}": tgt_m["confusion_matrix"],
            **{f"surviving_{cid}": hm["confusion_matrix"] for cid, hm in per_hosp.items()},
        }
        for stage_name, surv_m, tgt_m, _, per_hosp in stage_results
    }
    with open(exp_results_dir / "confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump(confusion_matrices, f, indent=2)
    with open(exp_results_dir / "unlearning_stats.json", "w", encoding="utf-8") as f:
        json.dump(unlearn_stats, f, indent=2)
    with open(exp_results_dir / "dacm_recovery_history.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_epoch": recovery_meta.get("selected_epoch"),
                "selection_criterion": recovery_meta.get("selection_criterion"),
                "recovery_collapsed": recovery_meta.get("recovery_collapsed"),
                "epoch_history": recovery_meta.get("epoch_history", []),
            },
            f,
            indent=2,
        )
    with open(exp_results_dir / "parameter_distances.json", "w", encoding="utf-8") as f:
        json.dump(param_distances, f, indent=2)
    with open(exp_results_dir / "logit_comparison.json", "w", encoding="utf-8") as f:
        json.dump(logit_comparison, f, indent=2)
    with open(exp_results_dir / "forgetting_assessment.json", "w", encoding="utf-8") as f:
        json.dump(forgetting_assessment, f, indent=2)
    with open(exp_results_dir / "privacy_accountant.json", "w", encoding="utf-8") as f:
        json.dump(privacy_summary, f, indent=2)
    with open(exp_results_dir / "timings.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "unlearning_sec": round(t_unlearn_sec, 4),
                "dacm_recovery_sec": round(t_rec_sec, 4),
                "total_workflow_sec": round(time.perf_counter() - t_workflow_start, 4),
            },
            f,
            indent=2,
        )

    _print_banner(f"UNLEARNING WORKFLOW COMPLETE [{chosen_run_id}]")
    print(f"  Orig->Unlearned L2 : {param_distances['original_vs_unlearned']['l2_distance']:.6f}")
    print(f"  Unl->Recovered L2  : {param_distances['unlearned_vs_recovered']['l2_distance']:.6f}")
    print(f"  Artifacts saved    : {exp_results_dir}")
    print(f"  Checkpoints saved  : {exp_models_dir}")
    return True
