import flwr as fl
import os
import sys
import subprocess
import time
import math
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import Optional, Dict, Any, Set, Tuple
from collections import OrderedDict

# Ensure 'src' package is importable regardless of where the script is run from
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from env_config import load_environment_file

# Load environment variables from .env file if present
_curr = SRC_DIR
load_environment_file([
    Path.cwd() / ".env",
    _curr / ".env",
    _curr.parent / ".env",
    _curr.parent.parent / ".env",
])

VERBOSE_LOGGING = os.environ.get("VERBOSE_LOGGING", "0") == "1"

if not VERBOSE_LOGGING:
    import logging
    logging.getLogger("flwr").setLevel(logging.WARNING)

from flwr.common import (
    parameters_to_ndarrays,
    ndarrays_to_parameters,
    Scalar,
)

from paths import RESULTS_DIR, MODELS_DIR, APPROVED_MODELS_DIR, RUNS_MODELS_DIR
from model import ChestCNN, pooled_binary_metrics
from device_utils import get_device
from model_diagnostics import parameter_hash, parameter_update_statistics
from quantization import dequantize_parameters
from checkpoint_manager import (
    verify_checkpoint,
    save_checkpoint_atomic,
    load_raw_state_dict
)
from run_manager import RetrainingRunManager
from model_approval import ModelApprovalGate

# Trust / Tagging Module (Phase 1)
try:
    from trust_manager import trust_manager as _tm
    _TRUST_OK = True
except Exception as _te:
    _TRUST_OK = False
    print(f"[TrustManager] Import warning: {_te}")

# --------------------------------------------------
# Paths & Periodic Retraining Configuration
# --------------------------------------------------

USE_DP = os.environ.get("USE_DP", "0") == "1"
USE_QUANTIZATION = os.environ.get("USE_QUANTIZATION", "1") == "1"
TOTAL_ROUNDS = int(os.environ.get("NUM_ROUNDS", "10"))
TRAINING_MODE = os.environ.get("TRAINING_MODE", "warm_start").strip().lower()
if TRAINING_MODE not in ("fresh", "warm_start"):
    raise ValueError("TRAINING_MODE must be 'fresh' or 'warm_start'.")
ALLOW_RANDOM_FALLBACK = os.environ.get("ALLOW_RANDOM_FALLBACK", "0").strip() in ("1", "true")
INIT_MODEL_PATH_ENV = os.environ.get("INIT_MODEL_PATH", "").strip()
SPLIT_SEED = int(os.environ.get("SPLIT_SEED", "42"))
TRAIN_RATIO = float(os.environ.get("TRAIN_RATIO", "0.70"))
VALIDATION_RATIO = float(os.environ.get("VALIDATION_RATIO", "0.15"))
TEST_RATIO = float(os.environ.get("TEST_RATIO", "0.15"))
EXPERIMENT_SEED = int(os.environ.get("EXPERIMENT_SEED", str(SPLIT_SEED)))
DP_NOISE_MULTIPLIER = float(os.environ.get("DP_NOISE_MULTIPLIER", "1.0"))
DP_MAX_GRAD_NORM = float(os.environ.get("DP_MAX_GRAD_NORM", "1.0"))
DP_DELTA = float(os.environ.get("DP_DELTA", "1e-5"))
DP_ACCOUNTANT = os.environ.get("DP_ACCOUNTANT", "prv").strip().lower()
LOCAL_EPOCHS = int(os.environ.get("LOCAL_EPOCHS", "2"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "0.001"))
BATCH_SIZE = int(os.environ["BATCH_SIZE"]) if "BATCH_SIZE" in os.environ else None

EARLY_STOPPING_ENABLED = os.environ.get("EARLY_STOPPING_ENABLED", "1").strip() in ("1", "true")
EARLY_STOPPING_PATIENCE = int(os.environ.get("EARLY_STOPPING_PATIENCE", "5"))
EARLY_STOPPING_MIN_DELTA = float(os.environ.get("EARLY_STOPPING_MIN_DELTA", "0.001"))
MIN_ROUNDS = int(os.environ.get("MIN_ROUNDS", "5"))

if "EXPERIMENT_NAME" in os.environ:
    SUFFIX = os.environ["EXPERIMENT_NAME"]
elif USE_DP:
    SUFFIX = "c_dp"
elif USE_QUANTIZATION:
    SUFFIX = "b_quantized"
else:
    SUFFIX = "a_pure"

RESULTS_DIR_SUFFIX = RESULTS_DIR / SUFFIX
RESULTS_DIR_SUFFIX.mkdir(parents=True, exist_ok=True)

MODEL_DIR = MODELS_DIR
MODEL_PATH = MODEL_DIR / f"global_model_{SUFFIX}.pth"

# Initialize Run Manager (Non-destructive: does not delete historical metrics)
RUN_ID = os.environ.get("RUN_ID", None)
run_manager: RetrainingRunManager
METRICS_FILE = RESULTS_DIR_SUFFIX / f"metrics_{SUFFIX}.csv"
ROUND_METRICS_FILE = RESULTS_DIR_SUFFIX / f"round_metrics_{SUFFIX}.csv"

device = get_device()
print(f"[Server] Central device: {device}")
print(f"[Server] Training mode: {TRAINING_MODE} (ALLOW_RANDOM_FALLBACK={ALLOW_RANDOM_FALLBACK})")
print(f"[Server] Dataset split seed: {SPLIT_SEED}")
print(
    f"[Server] DP configuration: enabled={USE_DP}, noise_multiplier="
    f"{DP_NOISE_MULTIPLIER}, max_grad_norm={DP_MAX_GRAD_NORM}, delta={DP_DELTA}"
)

round_start_times = {}

# --------------------------------------------------
# Setup Initial Model & Warm-Start Verification
# --------------------------------------------------

def setup_initial_model(
    training_mode: str,
    init_path_str: str,
    allow_random: bool,
    manager: RetrainingRunManager,
    target_device: torch.device
) -> Tuple[ChestCNN, fl.common.Parameters, Optional[str], Optional[str]]:
    """
    Initialize global model for the periodic retraining cycle.
    In warm-start mode, strictly verifies checkpoint integrity and parameters.
    Saves initial_model.pth to the run models directory.
    """
    parent_model_id = None
    parent_run_id = None
    historical_hashes: Dict[str, str] = {}

    if training_mode == "fresh":
        seed = int(os.environ.get("EXPERIMENT_SEED", os.environ.get("SPLIT_SEED", "42")))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = ChestCNN().to(target_device)
        candidate_paths = {
            Path(init_path_str).resolve() if init_path_str else None,
            (APPROVED_MODELS_DIR / "global_model.pth").resolve(),
            (APPROVED_MODELS_DIR / "previous_global_model.pth").resolve(),
            MODEL_PATH.resolve(),
        }
        prior_run_checkpoints = [
            path
            for pattern in (
                "*/best_model.pth",
                "*/final_model.pth",
                "*/final_selected_model.pth",
            )
            for path in RUNS_MODELS_DIR.glob(pattern)
            if path.is_file()
        ]
        if prior_run_checkpoints:
            candidate_paths.add(
                max(prior_run_checkpoints, key=lambda path: path.stat().st_mtime).resolve()
            )
        for candidate in sorted(
            (path for path in candidate_paths if path is not None and path.is_file()),
            key=str,
        ):
            is_valid, message, previous_state, _ = verify_checkpoint(
                candidate,
                expected_model=model,
                allow_random_fallback=True,
            )
            if not is_valid:
                print(
                    f"[FRESH_INIT] Historical checkpoint comparison skipped: "
                    f"{candidate} ({message})"
                )
                continue
            previous_hash = parameter_hash(previous_state)
            historical_hashes[str(candidate)] = previous_hash
            if previous_hash == parameter_hash(model.state_dict()):
                raise RuntimeError(
                    f"Fresh random initialization matches historical checkpoint "
                    f"{candidate}; choose a different EXPERIMENT_SEED."
                )
        print("[Server] Training mode: FRESH")
        print("[Server] Model initialization: RANDOM")
        print("[Server] Checkpoint loaded for initialization: NO")
        print("[Server] Previous optimizer state loaded: NO")
        print("[Server] DP accountant: NEW per client process")
        print(f"[Server] Experiment ID: {manager.run_id}")
        print(f"[Server] Dataset split seed: {os.environ.get('SPLIT_SEED', '42')}")
        print(
            f"[Server] DP configuration: enabled={USE_DP}, "
            f"noise_multiplier={DP_NOISE_MULTIPLIER}, "
            f"max_grad_norm={DP_MAX_GRAD_NORM}, delta={DP_DELTA}"
        )
    elif training_mode == "warm_start":
        model = ChestCNN().to(target_device)
        candidate_path = None
        if init_path_str:
            candidate_path = Path(init_path_str)
        elif (APPROVED_MODELS_DIR / "global_model.pth").exists():
            candidate_path = APPROVED_MODELS_DIR / "global_model.pth"
        elif MODEL_PATH.exists():
            candidate_path = MODEL_PATH

        if not candidate_path or not candidate_path.exists():
            if not allow_random:
                configured_path = init_path_str or "<not set>"
                raise FileNotFoundError(
                    "[WARM_START_FATAL] Warm-start selected, but no valid global "
                    "checkpoint was found. "
                    f"INIT_MODEL_PATH={configured_path}; "
                    f"checked={candidate_path or '<no fallback path>'}. "
                    "For a first run, set TRAINING_MODE=fresh. "
                    "For retraining, set INIT_MODEL_PATH to an existing approved "
                    "global_model.pth. "
                    "ALLOW_RANDOM_FALLBACK=1 is available only when random "
                    "initialization is explicitly intended."
                )
            print("[WARM_START] Checkpoint missing. Falling back to fresh random weights (ALLOW_RANDOM_FALLBACK=1).")
            training_mode = "fresh"
        else:
            is_valid, err_msg, state_dict, metadata = verify_checkpoint(
                candidate_path,
                expected_model=model,
                allow_random_fallback=allow_random
            )
            if not is_valid:
                raise RuntimeError(f"[WARM_START_FATAL] Invalid checkpoint: {err_msg}")

            model.load_state_dict(state_dict)
            parent_model_id = str(candidate_path)
            parent_run_id = metadata.get("run_id") or metadata.get("promoted_from_run")
            print(f"[WARM_START] Verified and loaded warm-start checkpoint: {candidate_path}")
            if parent_run_id:
                print(f"[WARM_START] Linked parent run ID: {parent_run_id}")

    # Convert model parameters for Flower
    ndarrays = [v.cpu().numpy() for v in model.state_dict().values()]
    initial_params = ndarrays_to_parameters(ndarrays)
    initial_model_hash = parameter_hash(model.state_dict())

    # Save initial_model.pth atomically
    init_meta = {
        "run_id": manager.run_id,
        "training_mode": training_mode,
        "parent_model_id": parent_model_id,
        "parent_run_id": parent_run_id,
        "parent_checkpoint_identifier": parent_model_id,
        "experiment_seed": int(os.environ.get("EXPERIMENT_SEED", os.environ.get("SPLIT_SEED", "42"))),
        "model_hash": initial_model_hash,
        "historical_checkpoint_hashes": historical_hashes,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ")
    }
    save_checkpoint_atomic(model.state_dict(), manager.initial_model_path, metadata=init_meta)
    print(f"[Server] Saved initial model checkpoint: {manager.initial_model_path}")
    print(f"[Server] Initial model hash: {initial_model_hash}")

    return model, initial_params, parent_model_id, parent_run_id


# --------------------------------------------------
# Persistent Exclusion Helpers
# --------------------------------------------------

def _get_excluded_cids(excluded_names: set) -> set:
    if not _TRUST_OK or not excluded_names:
        return set()
    return {
        cid
        for cid, name in _tm.cid_to_name.items()
        if name in excluded_names
    }


def _check_promote_to_excluded(
    quarantined_names: Set[str],
    excluded_names: Set[str],
    rejected_names: Optional[Set[str]] = None,
) -> set:
    newly_excluded: set = set()
    if not _TRUST_OK:
        return newly_excluded

    if rejected_names is None:
        rejected_names = set()

    name_to_cid = {v: k for k, v in _tm.cid_to_name.items()}

    def _get_tag(name: str) -> Optional[str]:
        trust_info = None
        if hasattr(_tm, "client_state") and name in _tm.client_state:
            trust_info = _tm.client_state[name].get("latest_trust")
        if not trust_info:
            cid = name_to_cid.get(name)
            if cid:
                trust_info = _tm.get_trust_for_cid(cid)
        return trust_info.get("tag") if trust_info else None

    for name in quarantined_names:
        if name in excluded_names:
            continue
        tag = _get_tag(name)
        if tag in ("SUSPICIOUS", "UNTRUSTED"):
            newly_excluded.add(name)
            print(f"[EXCL] {name} -> PERMANENTLY EXCLUDED (QUARANTINE + {tag} tag).")

    for name in rejected_names:
        if name in excluded_names or name in newly_excluded:
            continue
        tag = _get_tag(name)
        if tag == "UNTRUSTED":
            newly_excluded.add(name)
            print(f"[EXCL] {name} -> PERMANENTLY EXCLUDED (REJECT + UNTRUSTED tag).")

    return newly_excluded


# --------------------------------------------------
# Custom FedAvg Strategy with Periodic Retraining Features
# --------------------------------------------------

class SaveModelStrategy(fl.server.strategy.FedAvg):

    def __init__(
        self,
        run_manager_inst: RetrainingRunManager,
        total_rounds: int = 10,
        early_stopping_enabled: bool = True,
        early_stopping_patience: int = 5,
        early_stopping_min_delta: float = 0.001,
        min_rounds: int = 5,
        *args,
        **kwargs
    ):
        self.evaluation_split = "validation"
        self.evaluation_mode = "validation"
        self.best_parameters: Optional[fl.common.Parameters] = None
        self.baseline_test_metrics: Optional[Dict[str, Any]] = None
        self.final_test_metrics: Optional[Dict[str, Any]] = None
        self.selected_checkpoint_metadata: Optional[Dict[str, Any]] = None
        kwargs["on_evaluate_config_fn"] = self._evaluation_config
        self._global_parameters = kwargs.get("initial_parameters")
        super().__init__(*args, **kwargs)
        self.run_manager = run_manager_inst
        self.total_rounds = total_rounds
        self.dacm_recovery_weight = 1.0
        self.dacu_recovery_weight = 1.0
        self.quarantined_clients: set = set()
        self.excluded_names: set = set()
        self.excluded_cids: set = set()

        self._initial_target_clients: int = int(
            self.min_fit_clients
        ) if hasattr(self, "min_fit_clients") else int(
            os.environ.get("TARGET_CLIENTS", "3")
        )

        # Early Stopping & Checkpoint Selection State
        self.early_stopping_enabled = early_stopping_enabled
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.min_rounds = min_rounds
        self.best_val_loss = float("inf")
        self.best_val_acc = 0.0
        self.best_round = 0
        self.patience_counter = 0
        self.early_stop_triggered = False
        self.early_stop_reason: Optional[str] = None

        self.current_round_parameters: Optional[fl.common.Parameters] = None
        self.current_round_number: int = 0

    def _evaluation_config(self, server_round: int) -> Dict[str, Scalar]:
        return {
            "evaluation_split": self.evaluation_split,
            "evaluation_mode": self.evaluation_mode,
            "run_id": self.run_manager.run_id,
        }

    def load_selected_checkpoint_parameters(self) -> fl.common.Parameters:
        """Load and validate the run's best-validation checkpoint for final testing."""
        checkpoint_path = self.run_manager.best_model_path
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"No best-validation checkpoint exists for run {self.run_manager.run_id}."
            )
        state_dict, metadata = load_raw_state_dict(checkpoint_path, map_location="cpu")
        if metadata.get("run_id") != self.run_manager.run_id:
            raise ValueError(
                f"Selected checkpoint run_id mismatch: expected "
                f"{self.run_manager.run_id}, got {metadata.get('run_id')}."
            )
        model = ChestCNN()
        model.load_state_dict(state_dict, strict=True)
        actual_hash = parameter_hash(model.state_dict())
        expected_hash = metadata.get("model_hash")
        if expected_hash and actual_hash != expected_hash:
            raise ValueError("Selected checkpoint parameter hash does not match metadata.")
        self.selected_checkpoint_metadata = metadata
        selected_parameters = ndarrays_to_parameters([
            value.detach().cpu().numpy()
            for value in model.state_dict().values()
        ])
        self.best_parameters = selected_parameters
        print(
            f"[CHECKPOINT] Loaded selected checkpoint for final test: {checkpoint_path} "
            f"(round={metadata.get('round')}, hash={actual_hash})"
        )
        return selected_parameters

    def save_final_selected_checkpoint(
        self,
        final_test_metrics: Dict[str, Any],
    ) -> Path:
        """Persist the exact validation-selected weights and their final test metrics."""
        if self.selected_checkpoint_metadata is None:
            raise RuntimeError("The selected validation checkpoint was not loaded.")
        state_dict, metadata = load_raw_state_dict(
            self.run_manager.best_model_path,
            map_location="cpu",
        )
        metadata = dict(metadata)
        metadata.update({
            "checkpoint_role": "final_selected",
            "final_test_metrics": final_test_metrics,
            "selected_checkpoint_hash": parameter_hash(state_dict),
        })
        save_checkpoint_atomic(
            state_dict,
            self.run_manager.final_selected_model_path,
            metadata=metadata,
        )
        return self.run_manager.final_selected_model_path

    def _refresh_exclusion(self) -> None:
        self.excluded_cids = _get_excluded_cids(self.excluded_names)

    def _reduce_quorum_for_exclusions(self) -> None:
        n_excluded = len(self.excluded_names)
        if n_excluded == 0:
            return
        new_target = max(1, self._initial_target_clients - n_excluded)
        new_min = max(1, new_target - 1)
        if self.min_fit_clients != new_target or self.min_available_clients > new_min:
            print(
                f"[EXCL] Adjusting Flower quorum: "
                f"min_fit_clients {self.min_fit_clients} -> {new_target}, "
                f"min_available_clients {self.min_available_clients} -> {new_min}"
            )
            self.min_fit_clients = new_target
            self.min_evaluate_clients = new_target
            self.min_available_clients = new_min

    def configure_fit(self, server_round, parameters, client_manager):
        round_start_times[server_round] = time.perf_counter()

        print("\n" + "=" * 60)
        print(f"Starting Federated Round {server_round}")
        print("=" * 60)

        self._refresh_exclusion()
        self._reduce_quorum_for_exclusions()

        if self.excluded_cids:
            all_cm_clients = client_manager.all()
            for exc_cid in list(self.excluded_cids):
                if exc_cid in all_cm_clients:
                    try:
                        client_manager.unregister(all_cm_clients[exc_cid])
                    except Exception:
                        pass

        if _TRUST_OK:
            try:
                _tm.set_global_params(parameters_to_ndarrays(parameters))
            except Exception:
                pass

        base_config = {
            "server_round": server_round,
            "use_quantization": bool(USE_QUANTIZATION),
            "use_dp": bool(USE_DP),
            "run_id": self.run_manager.run_id,
            "experiment_id": self.run_manager.run_id,
            "training_mode": TRAINING_MODE,
            "split_seed": SPLIT_SEED,
            "train_ratio": TRAIN_RATIO,
            "validation_ratio": VALIDATION_RATIO,
            "test_ratio": TEST_RATIO,
            "experiment_seed": EXPERIMENT_SEED,
            "dp_noise_multiplier": DP_NOISE_MULTIPLIER,
            "dp_max_grad_norm": DP_MAX_GRAD_NORM,
            "dp_delta": DP_DELTA,
            "dp_accountant": DP_ACCOUNTANT,
            "local_epochs": LOCAL_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE if BATCH_SIZE is not None else -1,
        }

        dacm_weight = getattr(self, 'dacm_recovery_weight', getattr(self, 'dacu_recovery_weight', 1.0))
        base_config["pneumonia_weight"] = float(dacm_weight)

        available_clients = client_manager.num_available()
        sample_size = min(self.min_fit_clients, available_clients)

        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=self.min_available_clients
        )

        if self.excluded_cids:
            clients = [c for c in clients if c.cid not in self.excluded_cids]

        result = []
        for client in clients:
            config = dict(base_config)
            result.append((client, fl.common.FitIns(parameters, config)))

        return result

    def configure_evaluate(self, server_round, parameters, client_manager):
        self._refresh_exclusion()
        self._reduce_quorum_for_exclusions()

        if self.excluded_cids:
            all_cm_clients = client_manager.all()
            for exc_cid in list(self.excluded_cids):
                if exc_cid in all_cm_clients:
                    try:
                        client_manager.unregister(all_cm_clients[exc_cid])
                    except Exception:
                        pass

        config: Dict[str, Scalar] = {
            "server_round": server_round,
            "run_id": self.run_manager.run_id,
            "training_mode": TRAINING_MODE,
            "use_dp": USE_DP,
            "split_seed": SPLIT_SEED,
            **self._evaluation_config(server_round),
        }
        evaluate_ins = fl.common.EvaluateIns(parameters, config)
        available_clients = client_manager.num_available()
        sample_size = min(self.min_evaluate_clients, available_clients)

        clients = client_manager.sample(
            num_clients=sample_size,
            min_num_clients=self.min_available_clients
        )

        if self.excluded_cids:
            clients = [c for c in clients if c.cid not in self.excluded_cids]

        return [(client, evaluate_ins) for client in clients]

    def aggregate_fit(self, server_round, results, failures):
        aggregation_start = time.perf_counter()
        before_parameters = self._global_parameters
        before_arrays = (
            parameters_to_ndarrays(before_parameters)
            if before_parameters is not None
            else []
        )
        before_hash = parameter_hash(before_arrays) if before_arrays else ""
        dequantized_results = []

        for client_proxy, fit_res in results:
            try:
                print(
                    f"[Server] Client {fit_res.metrics.get('client_name', client_proxy.cid)} "
                    f"round {server_round}: received="
                    f"{fit_res.metrics.get('global_model_hash_received', 'missing')}, "
                    f"before={fit_res.metrics.get('model_hash_before_training', 'missing')}, "
                    f"after={fit_res.metrics.get('model_hash_after_training', 'missing')}, "
                    f"update_l2={fit_res.metrics.get('local_update_l2_norm', 'missing')}, "
                    f"changed={fit_res.metrics.get('model_parameters_changed', 'missing')}, "
                    f"returned={fit_res.metrics.get('returned_parameters_hash', 'missing')}"
                )
                raw_params = parameters_to_ndarrays(fit_res.parameters)
                client_metric_quant = fit_res.metrics.get("is_quantized", None)

                if client_metric_quant is True:
                    is_quant = True
                elif client_metric_quant is False:
                    is_quant = False
                else:
                    is_quant = (
                        len(raw_params) > 0
                        and len(raw_params) % 2 == 0
                        and raw_params[1].dtype == np.int8
                    )

                if is_quant:
                    fp32_parameters = dequantize_parameters(raw_params)
                    fit_res.parameters = ndarrays_to_parameters(fp32_parameters)
                    dequantized_results.append((client_proxy, fit_res))
                else:
                    dequantized_results.append((client_proxy, fit_res))
            except Exception as e:
                print(f"[Server] Error processing update from client {client_proxy.cid}: {e}")

        if _TRUST_OK:
            try:
                for _cp, _fit_res in dequantized_results:
                    _cname = _fit_res.metrics.get("client_name", f"Client_{_cp.cid[:8]}")
                    _cndarrs = parameters_to_ndarrays(_fit_res.parameters)
                    _tm.record_update(_cname, _cndarrs, _cp.cid, _fit_res.metrics)
                for _fail in failures:
                    if isinstance(_fail, tuple) and len(_fail) >= 1:
                        _fail_cp = _fail[0]
                        if hasattr(_fail_cp, "cid"):
                            _tm.record_dropout(_fail_cp.cid)
            except Exception as _e:
                print(f"[TrustManager] aggregate_fit warning: {_e}")

        # Drop updates from any reconnected permanently excluded clients
        clean_dequantized = []
        for _cp, _fit_res in dequantized_results:
            _cname = _fit_res.metrics.get("client_name", f"Client_{_cp.cid[:8]}")
            if _cname in self.excluded_names:
                self.excluded_cids.add(_cp.cid)
                continue
            clean_dequantized.append((_cp, _fit_res))
        dequantized_results = clean_dequantized

        # Pre-Aggregation Trust Gate
        accepted_results = []
        quarantined_results = []
        rejected_results = []

        if _TRUST_OK:
            try:
                _decisions = _tm.get_pre_agg_decisions()
                for _cp, _fit_res in dequantized_results:
                    _cname = _fit_res.metrics.get("client_name", f"Client_{_cp.cid[:8]}")
                    _dec = _decisions.get(_cname, "ACCEPT")

                    if _dec == "ACCEPT":
                        accepted_results.append((_cp, _fit_res))
                    elif _dec == "QUARANTINE":
                        quarantined_results.append((_cp, _fit_res))
                        self.quarantined_clients.add(_cname)
                    else:
                        rejected_results.append((_cp, _fit_res))

                _newly_quarantined_names = {
                    _fit_res.metrics.get("client_name", f"Client_{_cp.cid[:8]}")
                    for _cp, _fit_res in quarantined_results
                }
                _newly_rejected_names = {
                    _fit_res.metrics.get("client_name", f"Client_{_cp.cid[:8]}")
                    for _cp, _fit_res in rejected_results
                }
                if _newly_quarantined_names or _newly_rejected_names:
                    _newly_excluded = _check_promote_to_excluded(
                        quarantined_names=_newly_quarantined_names,
                        excluded_names=self.excluded_names,
                        rejected_names=_newly_rejected_names,
                    )
                    if _newly_excluded:
                        self.excluded_names.update(_newly_excluded)
                        self.excluded_cids = _get_excluded_cids(self.excluded_names)
                        self._reduce_quorum_for_exclusions()

                if not accepted_results:
                    accepted_results = dequantized_results
            except Exception as _ge:
                accepted_results = dequantized_results
        else:
            accepted_results = dequantized_results

        aggregated_parameters, aggregated_metrics = super().aggregate_fit(
            server_round,
            accepted_results,
            failures,
        )
        if aggregated_parameters is not None:
            after_arrays = parameters_to_ndarrays(aggregated_parameters)
            after_hash = parameter_hash(after_arrays)
            before_map = {str(index): value for index, value in enumerate(before_arrays)}
            after_map = {str(index): value for index, value in enumerate(after_arrays)}
            update_l2, update_max_abs, global_changed = parameter_update_statistics(
                before_map,
                after_map,
            ) if before_arrays else (0.0, 0.0, True)
            self._global_parameters = aggregated_parameters
            if aggregated_metrics is None:
                aggregated_metrics = {}
            aggregated_metrics.update({
                "global_model_hash_before_aggregation": before_hash,
                "global_model_hash_after_aggregation": after_hash,
                "aggregated_update_l2_norm": float(update_l2),
                "aggregated_update_max_abs_difference": float(update_max_abs),
                "global_model_changed": bool(global_changed),
            })
            print(
                f"[Server] Round {server_round} aggregation: "
                f"changed={global_changed}, update_l2={update_l2:.8g}, "
                f"update_max_abs={update_max_abs:.8g}, before={before_hash}, "
                f"after={after_hash}"
            )

        aggregation_time = (time.perf_counter() - aggregation_start)
        successful_clients = len(dequantized_results)
        failed_clients = len(failures)
        round_time = (time.perf_counter() - round_start_times[server_round]) if server_round in round_start_times else 0

        # Store current aggregated parameters and round number for exact checkpoint binding
        self.current_round_parameters = aggregated_parameters
        self.current_round_number = server_round

        # DACM Distribution Audit
        total_normal = 0
        total_pneumonia = 0
        for _, fit_res in results:
            normal_count = fit_res.metrics.get("normal_count", 0)
            pneumonia_count = fit_res.metrics.get("pneumonia_count", 0)
            if isinstance(normal_count, (int, float)):
                total_normal += normal_count
            if isinstance(pneumonia_count, (int, float)):
                total_pneumonia += pneumonia_count

        total = total_normal + total_pneumonia
        if total > 0:
            gamma = total_pneumonia / total
            tau_safe = 0.50
            if gamma < tau_safe:
                alpha = 3.0
                self.dacm_recovery_weight = 1.0 + alpha * math.log(tau_safe / gamma)
            else:
                self.dacm_recovery_weight = 1.0

        # Round timing record
        round_data = pd.DataFrame([[
            server_round,
            successful_clients,
            failed_clients,
            aggregation_time,
            round_time
        ]], columns=[
            "Round", "Successful_Clients", "Failed_Clients",
            "Aggregation_Time_sec", "Total_Round_Time_sec"
        ])
        round_data.to_csv(
            ROUND_METRICS_FILE,
            mode="a",
            header=not os.path.exists(ROUND_METRICS_FILE),
            index=False
        )

        return (aggregated_parameters, aggregated_metrics)

    def aggregate_evaluate(self, server_round, results, failures):
        """
        Aggregate validation evaluation results from hospital clients.
        Performs exact checkpoint selection and checks early-stopping criteria.
        """
        if not results:
            return None, {}

        metrics_list = [(res.num_examples, res.metrics) for _, res in results]
        total_examples = sum(num_examples for num_examples, _ in metrics_list)

        def metric_float(metrics: Dict[str, Scalar], key: str, default: float = 0.0) -> float:
            value = metrics.get(key, default)
            return float(value) if isinstance(value, (int, float)) else default

        pooled_tp = sum(metric_float(m, "tp") for _, m in metrics_list)
        pooled_tn = sum(metric_float(m, "tn") for _, m in metrics_list)
        pooled_fp = sum(metric_float(m, "fp") for _, m in metrics_list)
        pooled_fn = sum(metric_float(m, "fn") for _, m in metrics_list)
        pooled_loss_sum = sum(
            metric_float(m, "loss_sum", metric_float(m, "loss") * num_examples)
            for num_examples, m in metrics_list
        )

        pooled_count = int(pooled_tp + pooled_tn + pooled_fp + pooled_fn)
        if pooled_count != total_examples:
            raise RuntimeError(
                f"Pooled confusion matrix sums to {pooled_count}, while clients "
                f"reported {total_examples} evaluation samples."
            )
        pooled = pooled_binary_metrics(
            tp=int(pooled_tp),
            tn=int(pooled_tn),
            fp=int(pooled_fp),
            fn=int(pooled_fn),
            loss_sum=pooled_loss_sum,
        )
        weighted_accuracy = pooled["accuracy"]
        weighted_loss = pooled["loss"]
        weighted_precision = pooled["precision"]
        weighted_recall = pooled["recall"]
        weighted_f1 = pooled["f1"]

        per_hospital = {}
        for num_examples, client_metrics in metrics_list:
            client_name = client_metrics.get("client_name")
            if not isinstance(client_name, str):
                continue
            hospital_counts = {
                "tp": int(metric_float(client_metrics, "tp")),
                "tn": int(metric_float(client_metrics, "tn")),
                "fp": int(metric_float(client_metrics, "fp")),
                "fn": int(metric_float(client_metrics, "fn")),
            }
            if sum(hospital_counts.values()) != num_examples:
                raise RuntimeError(
                    f"{client_name} confusion matrix sums to "
                    f"{sum(hospital_counts.values())}, but the client reported "
                    f"{num_examples} evaluation samples."
                )
            per_hospital[client_name] = {
                "total": int(num_examples),
                "correct": int(metric_float(client_metrics, "correct")),
                "loss": metric_float(client_metrics, "loss"),
                "accuracy": metric_float(client_metrics, "accuracy"),
                "precision": metric_float(client_metrics, "precision"),
                "recall": metric_float(client_metrics, "recall"),
                "f1": metric_float(client_metrics, "f1"),
                **hospital_counts,
                "actual_normal": int(metric_float(client_metrics, "actual_normal")),
                "actual_pneumonia": int(metric_float(client_metrics, "actual_pneumonia")),
                "predicted_normal": int(metric_float(client_metrics, "predicted_normal")),
                "predicted_pneumonia": int(metric_float(client_metrics, "predicted_pneumonia")),
            }
            if per_hospital[client_name]["actual_normal"] == 0:
                print(f"[WARNING] {client_name} evaluation has no NORMAL samples.")
            if per_hospital[client_name]["actual_pneumonia"] == 0:
                print(f"[WARNING] {client_name} evaluation has no PNEUMONIA samples.")
            if (
                per_hospital[client_name]["predicted_normal"] == 0
                or per_hospital[client_name]["predicted_pneumonia"] == 0
            ):
                print(f"[WARNING] {client_name} model predicts only one class.")

        if self.evaluation_mode in ("baseline_test", "final_test"):
            test_results = {
                "pooled": {
                    "accuracy": weighted_accuracy,
                    "precision": weighted_precision,
                    "recall": weighted_recall,
                    "f1": weighted_f1,
                    "loss": weighted_loss,
                    "total": total_examples,
                    "tp": pooled["tp"],
                    "tn": pooled["tn"],
                    "fp": pooled["fp"],
                    "fn": pooled["fn"],
                },
                "per_hospital": per_hospital,
            }
            if self.evaluation_mode == "baseline_test":
                self.baseline_test_metrics = test_results
            else:
                self.final_test_metrics = test_results

            print("\n" + "=" * 56)
            print(f"  DISTRIBUTED {self.evaluation_mode.replace('_', ' ').upper()}")
            print("=" * 56)
            print(f"  Clients Evaluated   : {len(results)}")
            print(f"  Total Test Samples  : {total_examples}")
            print(f"  Pooled Accuracy     : {weighted_accuracy * 100:.2f}%")
            print(f"  Pooled Loss         : {weighted_loss:.4f}")
            print(f"  Pooled F1 Score     : {weighted_f1:.4f}")
            print("=" * 56)
            return weighted_loss, {
                "accuracy": weighted_accuracy,
                "loss": weighted_loss,
                "f1": weighted_f1,
                "precision": weighted_precision,
                "recall": weighted_recall,
            }

        print("\n" + "=" * 56)
        if server_round == 0:
            print("  INITIAL DISTRIBUTED VALIDATION BASELINE")
        else:
            print(f"  GLOBAL ROUND {server_round} VALIDATION RESULTS")
        print("=" * 56)
        print(f"  Clients Evaluated   : {len(results)}")
        print(f"  Total Val Samples   : {total_examples}")
        print(f"  Pooled Accuracy     : {weighted_accuracy * 100:.2f}%")
        print(f"  Pooled Loss         : {weighted_loss:.4f}")
        print(f"  Pooled F1 Score     : {weighted_f1:.4f}")
        print(f"  Pooled Precision    : {weighted_precision:.4f}")
        print(f"  Pooled Recall       : {weighted_recall:.4f}")
        print("=" * 56)

        # Save to global and run-specific metrics files
        df_round = pd.DataFrame([[
            server_round, weighted_accuracy, weighted_loss,
            weighted_f1, weighted_precision, weighted_recall,
            pooled_tp, pooled_tn, pooled_fp, pooled_fn
        ]], columns=[
            "Round", "Accuracy", "Loss", "F1", "Precision", "Recall", "TP", "TN", "FP", "FN"
        ])
        df_round.to_csv(
            METRICS_FILE,
            mode="a",
            header=not os.path.exists(METRICS_FILE),
            index=False
        )
        df_round.to_csv(
            self.run_manager.round_metrics_path,
            mode="a",
            header=not os.path.exists(self.run_manager.round_metrics_path),
            index=False
        )
        if server_round == 0:
            initial_rows = []
            for _, metrics in metrics_list:
                initial_rows.append({
                    "client": metrics.get("client_name", "Unknown"),
                    "sample_count": int(metric_float(metrics, "total")),
                    "correct": int(metric_float(metrics, "correct")),
                    "incorrect": int(metric_float(metrics, "total") - metric_float(metrics, "correct")),
                    "tp": int(metric_float(metrics, "tp")),
                    "tn": int(metric_float(metrics, "tn")),
                    "fp": int(metric_float(metrics, "fp")),
                    "fn": int(metric_float(metrics, "fn")),
                    "loss": metric_float(metrics, "loss"),
                    "accuracy": metric_float(metrics, "accuracy"),
                    "precision": metric_float(metrics, "precision"),
                    "recall": metric_float(metrics, "recall"),
                    "f1": metric_float(metrics, "f1"),
                })
            pd.DataFrame(initial_rows).to_csv(self.run_manager.initial_metrics_path, index=False)

        # ==========================================================
        # EXACT CHECKPOINT SELECTION & ATOMIC PERSISTENCE
        # ==========================================================
        if self.current_round_parameters is not None:
            model = ChestCNN()
            params = parameters_to_ndarrays(self.current_round_parameters)
            params_dict = zip(model.state_dict().keys(), params)
            state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
            model.load_state_dict(state_dict, strict=True)

            improvement = self.best_val_loss - weighted_loss
            if improvement >= self.early_stopping_min_delta:
                print(f"[CHECKPOINT] Validation loss improved from {self.best_val_loss:.4f} to {weighted_loss:.4f} (delta={improvement:.4f} >= {self.early_stopping_min_delta:.4f}).")
                self.best_val_loss = weighted_loss
                self.best_val_acc = weighted_accuracy
                self.best_round = server_round
                self.patience_counter = 0
                self.best_parameters = self.current_round_parameters

                best_meta = {
                    "run_id": self.run_manager.run_id,
                    "training_mode": TRAINING_MODE,
                    "parent_model_id": self.run_manager.metadata.get("config", {}).get(
                        "parent_model_id"
                    ),
                    "parent_run_id": self.run_manager.metadata.get("config", {}).get(
                        "parent_run_id"
                    ),
                    "parent_checkpoint_identifier": self.run_manager.metadata.get(
                        "config", {}
                    ).get("parent_model_id"),
                    "round": server_round,
                    "model_hash": parameter_hash(model.state_dict()),
                    "validation_metrics": {
                        "loss": weighted_loss,
                        "accuracy": weighted_accuracy,
                        "f1": weighted_f1,
                        "precision": weighted_precision,
                        "recall": weighted_recall
                    }
                }
                save_checkpoint_atomic(model.state_dict(), self.run_manager.best_model_path, metadata=best_meta)
                self.run_manager.update_best(server_round, weighted_loss, weighted_accuracy)
                print(f"[CHECKPOINT] Atomically saved best model: {self.run_manager.best_model_path}")
            else:
                self.patience_counter += 1
                print(f"[EARLY STOPPING] No sufficient improvement ({improvement:.4f} < {self.early_stopping_min_delta:.4f}). Patience: {self.patience_counter}/{self.early_stopping_patience}")

                # Check Early Stopping
                if (
                    self.early_stopping_enabled
                    and server_round >= self.min_rounds
                    and self.patience_counter >= self.early_stopping_patience
                ):
                    self.early_stop_triggered = True
                    self.early_stop_reason = (
                        f"Validation loss did not improve by {self.early_stopping_min_delta} "
                        f"for {self.early_stopping_patience} consecutive rounds after round {self.min_rounds}"
                    )
                    print("\n" + "!" * 62)
                    print(f"  EARLY STOPPING TRIGGERED AT ROUND {server_round}")
                    print(f"  Reason: {self.early_stop_reason}")
                    print(f"  Best round was round {self.best_round} (Loss: {self.best_val_loss:.4f})")
                    print("!" * 62 + "\n")

            # Always save final model on last round or early stopping
            if server_round == self.total_rounds or self.early_stop_triggered:
                final_meta = {
                    "run_id": self.run_manager.run_id,
                    "training_mode": TRAINING_MODE,
                    "parent_checkpoint_identifier": self.run_manager.metadata.get(
                        "config", {}
                    ).get("parent_model_id"),
                    "final_round": server_round,
                    "best_round": self.best_round,
                    "final_metrics": {
                        "loss": weighted_loss,
                        "accuracy": weighted_accuracy,
                        "f1": weighted_f1
                    }
                }
                save_checkpoint_atomic(model.state_dict(), self.run_manager.final_model_path, metadata=final_meta)
                print(f"[CHECKPOINT] Saved final model checkpoint: {self.run_manager.final_model_path}")

                targets_to_unlearn = self.quarantined_clients | self.excluded_names
                if targets_to_unlearn:
                    print(
                        "[AUTO-UNLEARN] Skipped: the existing unlearning workflow "
                        "requires local hospital data and is not run by the data-free server."
                    )

        # Trust Module recording
        if _TRUST_OK:
            try:
                for _num_ex, _m in metrics_list:
                    _cname = _m.get("client_name", "Unknown")
                    if _cname == "Unknown":
                        continue
                    _tm.record_evaluation(
                        client_name=str(_cname),
                        accuracy=float(_m.get("accuracy", 0.0)),
                        loss=float(_m.get("loss", 0.0)),
                        f1=float(_m.get("f1", 0.0)),
                        precision=float(_m.get("precision", 0.0)),
                        recall=float(_m.get("recall", 0.0)),
                        num_examples=int(_num_ex),
                    )
                _tm.finalize_round(server_round)
            except Exception as _e:
                print(f"[TrustManager] evaluate_metrics warning: {_e}")

        return weighted_loss, {
            "accuracy": weighted_accuracy,
            "loss": weighted_loss,
            "f1": weighted_f1,
            "precision": weighted_precision,
            "recall": weighted_recall,
        }


# --------------------------------------------------
# Main Server Runner
# --------------------------------------------------

if __name__ == "__main__":
    from dropout_handler import AdaptiveServer

    run_manager = RetrainingRunManager(run_id=RUN_ID)
    METRICS_FILE = run_manager.results_dir / f"metrics_{SUFFIX}.csv"
    ROUND_METRICS_FILE = run_manager.results_dir / f"round_metrics_{SUFFIX}.csv"
    TARGET_CLIENTS = int(os.environ.get("TARGET_CLIENTS", "3"))
    MIN_CLIENTS = max(2, math.ceil(0.6 * TARGET_CLIENTS))
    if USE_DP:
        default_hard_deadline = 180.0
        default_round_timeout = 1800.0
    else:
        default_hard_deadline = 60.0
        default_round_timeout = 300.0
    DROPOUT_HARD_DEADLINE = float(
        os.environ.get("DROPOUT_HARD_DEADLINE", default_hard_deadline)
    )
    ROUND_TIMEOUT = float(os.environ.get("ROUND_TIMEOUT", default_round_timeout))
    FORCE_CPU = os.environ.get("FORCE_CPU", "0").strip().lower() in ("1", "true", "yes")

    # Initialize model (Fresh or Warm-Start with verification)
    global_model, init_params, parent_id, parent_run = setup_initial_model(
        training_mode=TRAINING_MODE,
        init_path_str=INIT_MODEL_PATH_ENV,
        allow_random=ALLOW_RANDOM_FALLBACK,
        manager=run_manager,
        target_device=device
    )

    # Initialize Run Configuration
    run_config = {
        "run_id": run_manager.run_id,
        "experiment_id": run_manager.run_id,
        "training_mode": TRAINING_MODE,
        "parent_model_id": parent_id,
        "parent_run_id": parent_run,
        "total_rounds": TOTAL_ROUNDS,
        "target_clients": TARGET_CLIENTS,
        "min_clients": MIN_CLIENTS,
        "force_cpu": FORCE_CPU,
        "device": str(device),
        "dropout_hard_deadline": DROPOUT_HARD_DEADLINE,
        "round_timeout": ROUND_TIMEOUT,
        "use_dp": USE_DP,
        "dp_noise_multiplier": DP_NOISE_MULTIPLIER,
        "dp_max_grad_norm": DP_MAX_GRAD_NORM,
        "dp_delta": DP_DELTA,
        "dp_accountant": DP_ACCOUNTANT,
        "use_quantization": USE_QUANTIZATION,
        "local_epochs": LOCAL_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "batch_size_policy": (
            "explicit BATCH_SIZE"
            if BATCH_SIZE is not None
            else "client default: 4 for DP or CUDA; otherwise 32"
        ),
        "experiment_seed": EXPERIMENT_SEED,
        "architecture": "ChestCNN",
        "preprocessing": {
            "grayscale_channels": 1,
            "image_size": [128, 128],
            "normal_class_index": 0,
            "pneumonia_class_index": 1,
        },
        "early_stopping_enabled": EARLY_STOPPING_ENABLED,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "early_stopping_min_delta": EARLY_STOPPING_MIN_DELTA,
        "min_rounds": MIN_ROUNDS,
        "split_seed": SPLIT_SEED,
        "train_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "test_ratio": TEST_RATIO,
    }
    run_manager.init_run(run_config)

    gate = ModelApprovalGate(APPROVED_MODELS_DIR)
    baseline_parameters = None
    if gate.approved_model_path.exists():
        baseline_state, _ = load_raw_state_dict(gate.approved_model_path, map_location="cpu")
        baseline_model = ChestCNN()
        baseline_model.load_state_dict(baseline_state, strict=True)
        baseline_parameters = ndarrays_to_parameters([
            value.cpu().numpy() for value in baseline_model.state_dict().values()
        ])

    strategy = SaveModelStrategy(
        run_manager_inst=run_manager,
        total_rounds=TOTAL_ROUNDS,
        early_stopping_enabled=EARLY_STOPPING_ENABLED,
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
        early_stopping_min_delta=EARLY_STOPPING_MIN_DELTA,
        min_rounds=MIN_ROUNDS,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=TARGET_CLIENTS,
        min_evaluate_clients=TARGET_CLIENTS,
        min_available_clients=MIN_CLIENTS,
        initial_parameters=init_params,
    )

    client_manager = fl.server.SimpleClientManager()

    server = AdaptiveServer(
        client_manager=client_manager,
        strategy=strategy,
        target_clients=TARGET_CLIENTS,
        min_clients=MIN_CLIENTS,
        baseline_parameters=baseline_parameters,
        total_rounds=TOTAL_ROUNDS,
        hard_deadline=DROPOUT_HARD_DEADLINE,
        alpha=0.3,
        beta=0.3,
        k=1.0,
        suffix=SUFFIX,
        models_dir=str(MODEL_DIR)
    )

    FL_SERVER_BIND = os.environ.get("FL_SERVER_BIND", "0.0.0.0")
    FL_PORT = int(os.environ.get("FL_PORT", "8080"))
    bind_address = f"{FL_SERVER_BIND}:{FL_PORT}"

    print(f"Starting Periodic Retraining Federated Server...")
    print(f"  Run ID              : {run_manager.run_id}")
    print(f"  Training Mode       : {TRAINING_MODE}")
    print(f"  Binding on          : {bind_address}")
    print(f"  Target clients      : {TARGET_CLIENTS}")
    print(f"  Minimum clients     : {MIN_CLIENTS}")
    print(f"  FL rounds           : {TOTAL_ROUNDS}")
    print(f"  Early Stopping      : {EARLY_STOPPING_ENABLED} (patience={EARLY_STOPPING_PATIENCE}, min_delta={EARLY_STOPPING_MIN_DELTA}, min_rounds={MIN_ROUNDS})")
    print(f"  DP enabled          : {USE_DP}")
    print(f"  Quantization        : {USE_QUANTIZATION}")
    print()

    fl.server.start_server(
        server_address=bind_address,
        server=server,
        config=fl.server.ServerConfig(
            num_rounds=TOTAL_ROUNDS,
            round_timeout=ROUND_TIMEOUT
        ),
        grpc_max_message_length=1024*1024*1024
    )

    # --------------------------------------------------
    # Distributed final testing and model approval
    # --------------------------------------------------
    print("\n" + "=" * 65)
    print("  FINAL DISTRIBUTED TEST EVALUATION")
    print("=" * 65)

    test_results = strategy.final_test_metrics
    if test_results is None:
        raise RuntimeError("Federated clients did not return final test metrics.")
    selected_ckpt = strategy.save_final_selected_checkpoint(test_results)

    test_rows = []
    for h_id, m in sorted(test_results["per_hospital"].items()):
        test_rows.append({
            "client": h_id,
            "sample_count": m["total"],
            "correct": m["correct"],
            "incorrect": m["total"] - m["correct"],
            "tp": m["tp"],
            "tn": m["tn"],
            "fp": m["fp"],
            "fn": m["fn"],
            "actual_normal": m["actual_normal"],
            "actual_pneumonia": m["actual_pneumonia"],
            "predicted_normal": m["predicted_normal"],
            "predicted_pneumonia": m["predicted_pneumonia"],
            "loss": m["loss"],
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"]
        })
        print(f"  {h_id:<14} | Samples: {m['total']:<4} | Acc: {m['accuracy']*100:.2f}% | Loss: {m['loss']:.4f} | F1: {m['f1']:.4f} | Rec: {m['recall']:.4f}")

    p_test = test_results["pooled"]
    test_rows.append({
        "client": "POOLED_GLOBAL",
        "sample_count": p_test["total"],
        "correct": "",
        "incorrect": "",
        "tp": "",
        "tn": "",
        "fp": "",
        "fn": "",
        "actual_normal": p_test["tn"] + p_test["fp"],
        "actual_pneumonia": p_test["tp"] + p_test["fn"],
        "predicted_normal": p_test["tn"] + p_test["fn"],
        "predicted_pneumonia": p_test["tp"] + p_test["fp"],
        "loss": p_test["loss"],
        "accuracy": p_test["accuracy"],
        "precision": p_test["precision"],
        "recall": p_test["recall"],
        "f1": p_test["f1"]
    })
    print("-" * 65)
    print(f"  POOLED TEST    | Samples: {p_test['total']:<4} | Acc: {p_test['accuracy']*100:.2f}% | Loss: {p_test['loss']:.4f} | F1: {p_test['f1']:.4f} | Rec: {p_test['recall']:.4f}")
    print("=" * 65 + "\n")

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(run_manager.final_test_metrics_path, index=False)

    # --------------------------------------------------
    # MODEL APPROVAL WORKFLOW
    # --------------------------------------------------
    promoted, decision_reason = gate.decide_and_apply(
        candidate_path=selected_ckpt,
        candidate_metrics=test_results,
        run_id=run_manager.run_id,
        baseline_metrics=strategy.baseline_test_metrics
    )

    run_manager.finalize(
        final_round=strategy.current_round_number,
        early_stopped=strategy.early_stop_triggered,
        early_stopping_reason=strategy.early_stop_reason,
        final_test_metrics=p_test
    )
    run_manager.metadata["promotion_result"] = "PROMOTED" if promoted else "REJECTED"
    run_manager.metadata["promotion_reason"] = decision_reason
    run_manager.save_metadata()

    print(f"\n[Server] Retraining cycle finished successfully for Run {run_manager.run_id}!")

    sender_script = SRC_DIR.parent.parent / "prediction_app" / "server_sender.py"
    sender_config = Path(
        os.environ.get(
            "PREDICTION_APP_CONFIG",
            str(sender_script.parent / "config.json"),
        )
    )
    print(f"[ModelDelivery] Sending final selected checkpoint: {selected_ckpt}")
    try:
        delivery = subprocess.run(
            [
                sys.executable,
                str(sender_script),
                "--model",
                str(selected_ckpt),
                "--config",
                str(sender_config),
            ],
            cwd=str(SRC_DIR.parent.parent),
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if delivery.stdout:
            print(delivery.stdout.rstrip())
        if delivery.stderr:
            print(delivery.stderr.rstrip(), file=sys.stderr)
        if delivery.returncode:
            print(
                f"[ModelDelivery] Sender exited with status {delivery.returncode}; "
                "federated training remains complete."
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(
            f"[ModelDelivery] Could not complete model delivery: {exc}. "
            "Federated training remains complete."
        )
