"""
train_reference_ac.py
=====================
Train an independent two-client (Hospital_A + Hospital_C) FedAvg reference
ChestCNN model from scratch under the exact same DP-SGD, INT8 quantization,
seed, split, and validation-selection protocol as the 3-client Phase 1 FL run,
with Hospital_B strictly excluded from training, aggregation, and validation.

Writes isolated outputs to:
  - federated_healthcare/models/runs/<REF_RUN_ID>/
  - federated_healthcare/dashboard/results/runs/<REF_RUN_ID>/
Never modifies .env, historical runs, active_runs pointers, or approved/.
"""

import argparse
import copy
import csv
import json
import os
import random
import sys
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from env_config import load_environment_file

_LOADED_ENV = load_environment_file([
    Path.cwd() / ".env",
    SRC_DIR / ".env",
    SRC_DIR.parent / ".env",
    SRC_DIR.parent.parent / ".env",
])

from checkpoint_manager import load_raw_state_dict, save_checkpoint_atomic, verify_checkpoint
from dacm import get_client_class_counts
from device_utils import get_device
from model import ChestCNN, pooled_binary_metrics, train, train_dp
from model_diagnostics import parameter_hash, parameter_update_statistics
from paths import RUNS_MODELS_DIR, RUNS_RESULTS_DIR
from quantization import dequantize_parameters, quantize_parameters
from unlearn_workflow import _evaluate_model_detailed, _strip_private_arrays
from utils import inspect_partition_patient_leakage, load_partitions

ALLOWED_REFERENCE_CLIENTS = ("Hospital_A", "Hospital_C")
EXCLUDED_CLIENT = "Hospital_B"


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _state_dict_to_ndarrays(state_dict: Dict[str, torch.Tensor]) -> List[np.ndarray]:
    return [val.detach().cpu().numpy().copy() for val in state_dict.values()]


def _ndarrays_to_state_dict(
    keys: List[str], arrays: List[np.ndarray]
) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (k, torch.tensor(arr, dtype=torch.float32)) for k, arr in zip(keys, arrays)
    )


def _fedavg_ndarrays(
    updates: List[Tuple[List[np.ndarray], int]]
) -> List[np.ndarray]:
    total_examples = sum(n for _, n in updates)
    if total_examples <= 0:
        raise ValueError("Cannot aggregate FedAvg updates with 0 total examples.")
    n_tensors = len(updates[0][0])
    aggregated: List[np.ndarray] = []
    for idx in range(n_tensors):
        acc = np.zeros_like(updates[0][0][idx], dtype=np.float64)
        for arrs, n in updates:
            acc += arrs[idx].astype(np.float64) * (n / total_examples)
        aggregated.append(acc.astype(updates[0][0][idx].dtype))
    return aggregated


def _evaluate_pooled_metrics(
    model: ChestCNN,
    client_loaders: Dict[str, torch.utils.data.DataLoader],
    device: torch.device,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Evaluate model per surviving client and pool confusion counts strictly across A+C."""
    for cid in client_loaders:
        if cid == EXCLUDED_CLIENT or cid not in ALLOWED_REFERENCE_CLIENTS:
            raise RuntimeError(f"Disallowed client in reference evaluation: {cid!r}")

    per_client: Dict[str, Dict[str, Any]] = {}
    tp = tn = fp = fn = 0
    loss_sum = 0.0

    for cid, loader in client_loaders.items():
        m, _, _ = _evaluate_model_detailed(model, [loader], device)
        clean_m = _strip_private_arrays(m)
        per_client[cid] = clean_m
        cm = clean_m["confusion_matrix"]
        c_tn, c_fp = int(cm[0][0]), int(cm[0][1])
        c_fn, c_tp = int(cm[1][0]), int(cm[1][1])
        tn += c_tn
        fp += c_fp
        fn += c_fn
        tp += c_tp
        loss_sum += float(clean_m["loss"]) * int(clean_m["samples"])

    pooled = pooled_binary_metrics(tp=tp, tn=tn, fp=fp, fn=fn, loss_sum=loss_sum)
    pooled_logits_loaders = [client_loaders[c] for c in sorted(client_loaders)]
    pooled_detailed, _, _ = _evaluate_model_detailed(model, pooled_logits_loaders, device)
    pooled["macro_f1"] = float(pooled_detailed["macro_f1"])
    pooled["per_class"] = pooled_detailed["per_class"]
    pooled["confusion_matrix"] = pooled_detailed["confusion_matrix"]
    pooled["samples"] = int(pooled_detailed["samples"])
    return pooled, per_client


def run_reference_training(run_id: str) -> Dict[str, Any]:
    if not run_id or run_id in (".", "..") or Path(run_id).name != run_id:
        raise ValueError(f"Invalid reference run_id: {run_id!r}")

    ref_models_dir = RUNS_MODELS_DIR / run_id
    ref_results_dir = RUNS_RESULTS_DIR / run_id
    if ref_models_dir.exists() or ref_results_dir.exists():
        raise FileExistsError(
            f"Reference run ID {run_id!r} already exists; choose a unique ID."
        )

    # Read hyperparameters from .env / environment (matching Phase 1 settings)
    total_rounds = int(os.environ.get("NUM_ROUNDS", "15"))
    local_epochs = int(os.environ.get("LOCAL_EPOCHS", "3"))
    batch_size = int(os.environ.get("BATCH_SIZE", "4"))
    lr = float(os.environ.get("LEARNING_RATE", "0.001"))
    split_seed = int(os.environ.get("SPLIT_SEED", "42"))
    experiment_seed = int(os.environ.get("EXPERIMENT_SEED", str(split_seed)))
    train_ratio = float(os.environ.get("TRAIN_RATIO", "0.70"))
    val_ratio = float(os.environ.get("VALIDATION_RATIO", "0.15"))
    test_ratio = float(os.environ.get("TEST_RATIO", "0.15"))
    early_stopping_min_delta = float(os.environ.get("EARLY_STOPPING_MIN_DELTA", "0.001"))

    use_dp = os.environ.get("USE_DP", "1") == "1"
    use_quantization = os.environ.get("USE_QUANTIZATION", "1") == "1"
    dp_noise_multiplier = float(os.environ.get("DP_NOISE_MULTIPLIER", "0.3"))
    dp_max_grad_norm = float(os.environ.get("DP_MAX_GRAD_NORM", "1.0"))
    dp_delta = float(os.environ.get("DP_DELTA", "1e-5"))
    dp_accountant = os.environ.get("DP_ACCOUNTANT", "prv").strip().lower()

    device = get_device()
    _set_seeds(experiment_seed)

    ref_models_dir.mkdir(parents=True, exist_ok=False)
    ref_results_dir.mkdir(parents=True, exist_ok=False)
    (ref_results_dir / "clients").mkdir(parents=True, exist_ok=False)
    (ref_results_dir / "plots").mkdir(parents=True, exist_ok=False)

    print("=" * 68)
    print(f"  PHASE 2 — A+C RETRAINED REFERENCE [{run_id}]")
    print("=" * 68)
    print(f"  Participating clients : {list(ALLOWED_REFERENCE_CLIENTS)}")
    print(f"  Excluded client       : {EXCLUDED_CLIENT} (0 samples, 0 updates, 0 eval)")
    print(f"  Device                : {device}")
    print(f"  Rounds / Local Epochs : {total_rounds} / {local_epochs} (batch_size={batch_size}, lr={lr})")
    print(f"  DP-SGD                : {use_dp} (nm={dp_noise_multiplier}, C={dp_max_grad_norm}, delta={dp_delta}, acc={dp_accountant})")
    print(f"  INT8 Quantization     : {use_quantization}")
    print(f"  Split                 : seed={split_seed}, {train_ratio}/{val_ratio}/{test_ratio}")

    # Load ONLY Hospital_A and Hospital_C partitions
    train_loaders: Dict[str, torch.utils.data.DataLoader] = {}
    val_loaders: Dict[str, torch.utils.data.DataLoader] = {}
    test_loaders: Dict[str, torch.utils.data.DataLoader] = {}
    split_reports: Dict[str, Any] = {}
    client_counts: Dict[str, Dict[str, int]] = {}

    for cid in ALLOWED_REFERENCE_CLIENTS:
        assert cid != EXCLUDED_CLIENT
        tr, va, te, _ = load_partitions(
            client_id=cid,
            batch_size=batch_size,
            split_seed=split_seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            return_val=True,
            train_augment=True,
        )
        train_loaders[cid] = tr
        val_loaders[cid] = va
        test_loaders[cid] = te
        split_reports[cid] = inspect_partition_patient_leakage(tr, va, te, hospital_name=cid)
        client_counts[cid] = get_client_class_counts(cid, trainloader=tr)

    with open(ref_results_dir / "split_metadata.json", "w", encoding="utf-8") as f:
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
    with open(ref_results_dir / "patient_overlap_report.json", "w", encoding="utf-8") as f:
        json.dump(overlap_report, f, indent=2)

    # Initialize fresh random ChestCNN (never loaded from 3-hospital global model)
    _set_seeds(experiment_seed)
    global_model = ChestCNN().to(device)
    state_keys = list(global_model.state_dict().keys())
    init_hash = parameter_hash(global_model.state_dict())

    run_config = {
        "run_id": run_id,
        "role": "retrained_reference_AC_only",
        "participating_clients": list(ALLOWED_REFERENCE_CLIENTS),
        "excluded_clients": [EXCLUDED_CLIENT],
        "training_mode": "fresh",
        "total_rounds": total_rounds,
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "optimizer": "Adam",
        "experiment_seed": experiment_seed,
        "split_seed": split_seed,
        "train_ratio": train_ratio,
        "validation_ratio": val_ratio,
        "test_ratio": test_ratio,
        "train_augment": True,
        "use_dp": use_dp,
        "dp_noise_multiplier": dp_noise_multiplier,
        "dp_max_grad_norm": dp_max_grad_norm,
        "dp_delta": dp_delta,
        "dp_accountant": dp_accountant,
        "use_quantization": use_quantization,
        "early_stopping_enabled": False,
        "early_stopping_min_delta": early_stopping_min_delta,
        "device": str(device),
        "architecture": "ChestCNN",
        "preprocessing": {
            "grayscale_channels": 1,
            "image_size": [128, 128],
            "normal_class_index": 0,
            "pneumonia_class_index": 1,
        },
        "env_file": str(_LOADED_ENV) if _LOADED_ENV else None,
        "phase1_comparison_run_id": "FL-A-20261202-13",
    }
    with open(ref_results_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    initial_model_path = ref_models_dir / "initial_model.pth"
    best_model_path = ref_models_dir / "best_model.pth"
    final_model_path = ref_models_dir / "final_model.pth"
    final_selected_path = ref_models_dir / "final_selected_model.pth"

    save_checkpoint_atomic(
        global_model.state_dict(),
        initial_model_path,
        metadata={
            "run_id": run_id,
            "training_mode": "fresh",
            "participating_clients": list(ALLOWED_REFERENCE_CLIENTS),
            "excluded_clients": [EXCLUDED_CLIENT],
            "experiment_seed": experiment_seed,
            "model_hash": init_hash,
        },
    )

    # Set up per-client persistent DP PrivacyEngines (mirrors client.py)
    client_contexts: Dict[str, Dict[str, Any]] = {}
    for cid in ALLOWED_REFERENCE_CLIENTS:
        c_net = copy.deepcopy(global_model).to(device)
        ctx: Dict[str, Any] = {
            "net": c_net,
            "private_net": c_net,
            "optimizer": None,
            "trainloader": train_loaders[cid],
            "privacy_engine": None,
        }
        if use_dp:
            from opacus import PrivacyEngine

            pe = PrivacyEngine(accountant=dp_accountant)
            opt = torch.optim.Adam(c_net.parameters(), lr=lr)
            res = pe.make_private(
                module=c_net,
                optimizer=opt,
                data_loader=train_loaders[cid],
                noise_multiplier=dp_noise_multiplier,
                max_grad_norm=dp_max_grad_norm,
            )
            if len(res) == 4:
                p_net, dp_opt, dp_loader, _ = res
            else:
                p_net, dp_opt, dp_loader = res
            if getattr(p_net, "_module", None) is not c_net:
                raise RuntimeError(f"Opacus _module mismatch on {cid}")
            ctx.update({
                "private_net": p_net,
                "optimizer": dp_opt,
                "trainloader": dp_loader,
                "privacy_engine": pe,
            })
        client_contexts[cid] = ctx

    start_iso = datetime.utcnow().isoformat() + "Z"
    t_total_start = time.perf_counter()

    # Round 0 baseline validation strictly on A+C
    r0_pooled, r0_per_client = _evaluate_pooled_metrics(global_model, val_loaders, device)
    round_rows: List[Dict[str, Any]] = [{
        "Round": 0,
        "Accuracy": r0_pooled["accuracy"],
        "Loss": r0_pooled["loss"],
        "F1": r0_pooled["f1"],
        "Macro_F1": r0_pooled["macro_f1"],
        "Precision": r0_pooled["precision"],
        "Recall": r0_pooled["recall"],
        "TP": r0_pooled["tp"],
        "TN": r0_pooled["tn"],
        "FP": r0_pooled["fp"],
        "FN": r0_pooled["fn"],
        "Aggregation_Time_sec": 0.0,
        "Total_Round_Time_sec": 0.0,
    }]
    client_rows: List[Dict[str, Any]] = []
    for cid, cm in r0_per_client.items():
        client_rows.append({
            "client": cid,
            "round": 0,
            "record_type": "validation",
            "samples": cm["samples"],
            "accuracy": cm["accuracy"],
            "loss": cm["loss"],
            "precision": cm["precision"],
            "recall": cm["recall"],
            "f1": cm["f1"],
            "macro_f1": cm["macro_f1"],
            "epsilon": None,
            "delta": dp_delta if use_dp else None,
            "compression_ratio": None,
            "update_l2_norm": None,
            "training_time_sec": 0.0,
            "dp_batches": 0,
            "dp_optimizer_steps": 0,
        })

    print(
        f"  [Round 00] A+C Val Acc={r0_pooled['accuracy']*100:.2f}% | "
        f"Loss={r0_pooled['loss']:.4f} | MacroF1={r0_pooled['macro_f1']:.4f}"
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_round = 0
    latest_privacy: Dict[str, Any] = {}

    for srv_round in range(1, total_rounds + 1):
        t_round_start = time.perf_counter()
        global_sd = copy.deepcopy(global_model.state_dict())
        global_arrays = _state_dict_to_ndarrays(global_sd)
        global_hash_before = parameter_hash(global_sd)

        local_updates_for_agg: List[Tuple[List[np.ndarray], int]] = []

        for cid in ALLOWED_REFERENCE_CLIENTS:
            ctx = client_contexts[cid]
            c_net = ctx["net"]
            c_net.load_state_dict(copy.deepcopy(global_sd), strict=True)
            c_net.to(device)
            initial_local_sd = {k: v.detach().clone() for k, v in c_net.state_dict().items()}

            t_fit_start = time.perf_counter()
            if use_dp:
                ctx["private_net"].to(device)
                ctx["optimizer"].state.clear()
                dp_stats = train_dp(
                    private_net=ctx["private_net"],
                    optimizer=ctx["optimizer"],
                    trainloader=ctx["trainloader"],
                    privacy_engine=ctx["privacy_engine"],
                    epochs=local_epochs,
                    delta=dp_delta,
                    class_weight=1.0,
                    device=device,
                )
                eps = float(dp_stats["epsilon"])
                dp_batches = int(dp_stats["batches"])
                dp_steps = int(dp_stats["optimizer_steps"])
            else:
                opt = torch.optim.Adam(c_net.parameters(), lr=lr)
                train(
                    c_net,
                    ctx["trainloader"],
                    epochs=local_epochs,
                    class_weight=1.0,
                    device=device,
                    optimizer=opt,
                )
                eps = None
                dp_batches = 0
                dp_steps = 0

            fit_time = time.perf_counter() - t_fit_start
            upd_l2, upd_max, changed = parameter_update_statistics(initial_local_sd, c_net.state_dict())
            local_arrays = _state_dict_to_ndarrays(c_net.state_dict())

            fp32_bytes = sum(a.nbytes for a in local_arrays)
            if use_quantization:
                q_params, q_bytes, _, comp_ratio, _ = quantize_parameters(local_arrays)
                deq_arrays = dequantize_parameters(q_params)
            else:
                q_bytes = fp32_bytes
                comp_ratio = 1.0
                deq_arrays = local_arrays

            n_train = client_counts[cid]["TOTAL"]
            local_updates_for_agg.append((deq_arrays, n_train))

            latest_privacy[cid] = {
                "epsilon": eps,
                "delta": dp_delta if use_dp else None,
                "noise_multiplier": dp_noise_multiplier if use_dp else None,
                "max_grad_norm": dp_max_grad_norm if use_dp else None,
                "accountant": dp_accountant if use_dp else None,
                "last_round_batches": dp_batches,
                "last_round_optimizer_steps": dp_steps,
                "train_samples": n_train,
            }

            client_rows.append({
                "client": cid,
                "round": srv_round,
                "record_type": "training",
                "samples": n_train,
                "accuracy": None,
                "loss": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "macro_f1": None,
                "epsilon": eps,
                "delta": dp_delta if use_dp else None,
                "compression_ratio": comp_ratio,
                "update_l2_norm": float(upd_l2),
                "training_time_sec": float(fit_time),
                "dp_batches": dp_batches,
                "dp_optimizer_steps": dp_steps,
            })

        t_agg_start = time.perf_counter()
        assert len(local_updates_for_agg) == 2
        agg_arrays = _fedavg_ndarrays(local_updates_for_agg)
        agg_time = time.perf_counter() - t_agg_start
        agg_sd = _ndarrays_to_state_dict(state_keys, agg_arrays)
        global_model.load_state_dict(agg_sd, strict=True)
        global_model.to(device)
        global_hash_after = parameter_hash(global_model.state_dict())

        # Validation evaluation strictly on A+C
        val_pooled, val_per_client = _evaluate_pooled_metrics(global_model, val_loaders, device)
        round_time = time.perf_counter() - t_round_start

        for cid, cm in val_per_client.items():
            client_rows.append({
                "client": cid,
                "round": srv_round,
                "record_type": "validation",
                "samples": cm["samples"],
                "accuracy": cm["accuracy"],
                "loss": cm["loss"],
                "precision": cm["precision"],
                "recall": cm["recall"],
                "f1": cm["f1"],
                "macro_f1": cm["macro_f1"],
                "epsilon": latest_privacy[cid]["epsilon"],
                "delta": dp_delta if use_dp else None,
                "compression_ratio": None,
                "update_l2_norm": None,
                "training_time_sec": 0.0,
                "dp_batches": 0,
                "dp_optimizer_steps": 0,
            })

        round_rows.append({
            "Round": srv_round,
            "Accuracy": val_pooled["accuracy"],
            "Loss": val_pooled["loss"],
            "F1": val_pooled["f1"],
            "Macro_F1": val_pooled["macro_f1"],
            "Precision": val_pooled["precision"],
            "Recall": val_pooled["recall"],
            "TP": val_pooled["tp"],
            "TN": val_pooled["tn"],
            "FP": val_pooled["fp"],
            "FN": val_pooled["fn"],
            "Aggregation_Time_sec": float(agg_time),
            "Total_Round_Time_sec": float(round_time),
        })

        improvement = best_val_loss - val_pooled["loss"]
        saved_best = ""
        if improvement >= early_stopping_min_delta:
            best_val_loss = float(val_pooled["loss"])
            best_val_acc = float(val_pooled["accuracy"])
            best_round = srv_round
            save_checkpoint_atomic(
                global_model.state_dict(),
                best_model_path,
                metadata={
                    "run_id": run_id,
                    "round": srv_round,
                    "participating_clients": list(ALLOWED_REFERENCE_CLIENTS),
                    "excluded_clients": [EXCLUDED_CLIENT],
                    "model_hash": global_hash_after,
                    "validation_metrics_AC": {
                        "loss": best_val_loss,
                        "accuracy": best_val_acc,
                        "f1": float(val_pooled["f1"]),
                        "macro_f1": float(val_pooled["macro_f1"]),
                    },
                },
            )
            saved_best = " *BEST*"

        print(
            f"  [Round {srv_round:02d}/{total_rounds}] A+C Val Acc={val_pooled['accuracy']*100:.2f}% | "
            f"Loss={val_pooled['loss']:.4f} | MacroF1={val_pooled['macro_f1']:.4f} | "
            f"eps(A)={latest_privacy['Hospital_A']['epsilon']:.2f}, eps(C)={latest_privacy['Hospital_C']['epsilon']:.2f} | "
            f"t={round_time:.1f}s{saved_best}"
        )

    total_train_time = time.perf_counter() - t_total_start
    end_iso = datetime.utcnow().isoformat() + "Z"

    save_checkpoint_atomic(
        global_model.state_dict(),
        final_model_path,
        metadata={
            "run_id": run_id,
            "final_round": total_rounds,
            "best_round": best_round,
            "participating_clients": list(ALLOWED_REFERENCE_CLIENTS),
            "excluded_clients": [EXCLUDED_CLIENT],
            "model_hash": parameter_hash(global_model.state_dict()),
        },
    )

    # Load best A+C validation checkpoint for final A+C test evaluation
    best_sd, best_meta = load_raw_state_dict(best_model_path, map_location="cpu")
    selected_model = ChestCNN().to(device)
    selected_model.load_state_dict(best_sd, strict=True)
    selected_hash = parameter_hash(selected_model.state_dict())

    test_pooled, test_per_client = _evaluate_pooled_metrics(selected_model, test_loaders, device)

    save_checkpoint_atomic(
        selected_model.state_dict(),
        final_selected_path,
        metadata={
            **best_meta,
            "checkpoint_role": "final_selected_reference",
            "selected_checkpoint_hash": selected_hash,
            "final_test_metrics_AC": {
                k: v for k, v in test_pooled.items() if k != "per_class"
            },
        },
    )

    # Save CSVs & JSONs
    df_rounds = pd.DataFrame(round_rows)
    df_rounds.to_csv(ref_results_dir / "round_metrics.csv", index=False)

    df_clients = pd.DataFrame(client_rows)
    df_clients.to_csv(ref_results_dir / "client_metrics.csv", index=False)
    for cid in ALLOWED_REFERENCE_CLIENTS:
        df_clients[df_clients["client"] == cid].to_csv(
            ref_results_dir / "clients" / f"{cid}.csv", index=False
        )

    # Write final test metrics CSV and detailed JSON (including confusion matrix & per-class metrics)
    test_csv_rows = []
    for cid in ALLOWED_REFERENCE_CLIENTS:
        m = test_per_client[cid]
        cm = m["confusion_matrix"]
        test_csv_rows.append({
            "cohort": cid,
            "samples": m["samples"],
            "accuracy": m["accuracy"],
            "loss": m["loss"],
            "precision_pneumonia": m["precision"],
            "recall_pneumonia": m["recall"],
            "f1_pneumonia": m["f1"],
            "macro_f1": m["macro_f1"],
            "precision_normal": m["per_class"]["NORMAL"]["precision"],
            "recall_normal": m["per_class"]["NORMAL"]["recall"],
            "f1_normal": m["per_class"]["NORMAL"]["f1"],
            "tn": cm[0][0],
            "fp": cm[0][1],
            "fn": cm[1][0],
            "tp": cm[1][1],
        })
    test_csv_rows.append({
        "cohort": "POOLED_AC",
        "samples": test_pooled["samples"],
        "accuracy": test_pooled["accuracy"],
        "loss": test_pooled["loss"],
        "precision_pneumonia": test_pooled["precision"],
        "recall_pneumonia": test_pooled["recall"],
        "f1_pneumonia": test_pooled["f1"],
        "macro_f1": test_pooled["macro_f1"],
        "precision_normal": test_pooled["per_class"]["NORMAL"]["precision"],
        "recall_normal": test_pooled["per_class"]["NORMAL"]["recall"],
        "f1_normal": test_pooled["per_class"]["NORMAL"]["f1"],
        "tn": test_pooled["tn"],
        "fp": test_pooled["fp"],
        "fn": test_pooled["fn"],
        "tp": test_pooled["tp"],
    })
    pd.DataFrame(test_csv_rows).to_csv(ref_results_dir / "final_test_metrics.csv", index=False)

    final_test_payload = {
        "run_id": run_id,
        "selected_round": best_round,
        "selected_checkpoint": str(final_selected_path),
        "selected_checkpoint_hash": selected_hash,
        "participating_clients": list(ALLOWED_REFERENCE_CLIENTS),
        "excluded_clients": [EXCLUDED_CLIENT],
        "pooled_AC": test_pooled,
        "per_client": test_per_client,
    }
    with open(ref_results_dir / "final_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_test_payload, f, indent=2)

    privacy_payload = {
        "run_id": run_id,
        "use_dp": use_dp,
        "accountant": dp_accountant if use_dp else None,
        "delta": dp_delta if use_dp else None,
        "noise_multiplier": dp_noise_multiplier if use_dp else None,
        "max_grad_norm": dp_max_grad_norm if use_dp else None,
        "per_client": latest_privacy,
        "hospital_b_samples": 0,
        "hospital_b_updates": 0,
    }
    with open(ref_results_dir / "privacy_summary.json", "w", encoding="utf-8") as f:
        json.dump(privacy_payload, f, indent=2)

    metadata = {
        "run_id": run_id,
        "training_start_time": start_iso,
        "training_end_time": end_iso,
        "total_training_time_sec": float(total_train_time),
        "participating_clients": list(ALLOWED_REFERENCE_CLIENTS),
        "excluded_clients": [EXCLUDED_CLIENT],
        "best_round": best_round,
        "best_val_loss_AC": best_val_loss,
        "best_val_accuracy_AC": best_val_acc,
        "final_round": total_rounds,
        "selected_checkpoint_hash": selected_hash,
        "config": run_config,
        "final_test_metrics_AC": test_pooled,
    }
    with open(ref_models_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Save A+C training curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(df_rounds["Round"], df_rounds["Accuracy"], marker="o", label="Pooled A+C Val Accuracy")
    axes[0].set_title(f"{run_id} A+C Reference Validation Accuracy")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(df_rounds["Round"], df_rounds["Loss"], marker="x", color="red", label="Pooled A+C Val Loss")
    axes[1].set_title(f"{run_id} A+C Reference Validation Loss")
    axes[1].set_xlabel("Round")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(ref_results_dir / "plots" / "training_curves.png", dpi=150)
    plt.close(fig)

    # Verify strict ChestCNN load of final_selected_model.pth
    verify_res = verify_checkpoint(final_selected_path)
    ok, msg = bool(verify_res[0]), str(verify_res[1])
    if not ok:
        raise RuntimeError(f"Saved reference checkpoint verification failed: {msg}")

    print("\n" + "=" * 68)
    print(f"  PHASE 2 COMPLETE — {run_id} (time={total_train_time:.2f}s)")
    print("=" * 68)
    print(f"  Selected checkpoint : {final_selected_path} (round={best_round}, verified={ok})")
    print(
        f"  Pooled A+C Test     : Acc={test_pooled['accuracy']*100:.2f}% | "
        f"Loss={test_pooled['loss']:.4f} | MacroF1={test_pooled['macro_f1']:.4f} | "
        f"Prec={test_pooled['precision']:.4f} | Rec={test_pooled['recall']:.4f} | "
        f"F1={test_pooled['f1']:.4f}"
    )
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train isolated A+C retrained reference model.")
    parser.add_argument(
        "--run-id",
        type=str,
        default="REF-AC-20261204-01",
        help="Unique run ID for the A+C reference model.",
    )
    args = parser.parse_args()
    run_reference_training(run_id=args.run_id)
