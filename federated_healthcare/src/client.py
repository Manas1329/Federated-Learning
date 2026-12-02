import sys
import os
import time
import csv
from datetime import datetime
import flwr as fl
import torch
from collections import OrderedDict
from typing import Any, Optional
from model import ChestCNN, train, train_dp, evaluate_metrics
from utils import load_hospital_data
from device_utils import get_device
from model_diagnostics import parameter_hash, parameter_update_statistics

from quantization import (
    quantize_parameters,
)

from pathlib import Path
import sys

# Ensure 'src' package is importable regardless of where the script is run from
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Load environment variables from .env file if present (search cwd, src, parent, project root)
_curr = Path(__file__).resolve().parent
_candidates = [
    Path.cwd() / ".env",
    _curr / ".env",
    _curr.parent / ".env",
    _curr.parent.parent / ".env",
]
for _cand in _candidates:
    if _cand.exists():
        with open(_cand) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    k = key.strip()
                    if k not in os.environ:
                        os.environ[k] = val.strip()
        break

from paths import RUNS_RESULTS_DIR, resolve_data_path

# --------------------------------------------------
# Configuration
# --------------------------------------------------

# Experiment-only behavior must be explicitly enabled so normal runs cannot
# accidentally consume experiment environment variables.
RUN_MODE = os.environ.get("RUN_MODE", "normal").strip().lower()


def _is_experiment_enabled(variable_name):
    return RUN_MODE == "experiment" and variable_name in os.environ


# Get hospital/client name from environment
CLIENT_NAME = os.environ.get("CLIENT_NAME", "Hospital_A")

DATA_PATH = resolve_data_path(
    os.environ.get("DATA_PATH"),
    CLIENT_NAME
)

SERVER_ADDRESS = os.environ.get("SERVER_ADDRESS", "localhost:8080")
SPLIT_SEED = int(os.environ.get("SPLIT_SEED", "42"))
TRAIN_RATIO = float(os.environ.get("TRAIN_RATIO", "0.70"))
VALIDATION_RATIO = float(os.environ.get("VALIDATION_RATIO", "0.15"))
TEST_RATIO = float(os.environ.get("TEST_RATIO", "0.15"))

USE_QUANTIZATION = os.environ.get("USE_QUANTIZATION", "1") == "1"

USE_DP = os.environ.get(
    "USE_DP", "0"
) == "1"

DP_NOISE_MULTIPLIER = float(
    os.environ.get(
        "DP_NOISE_MULTIPLIER",
        "1.0"
    )
)

DP_MAX_GRAD_NORM = float(
    os.environ.get(
        "DP_MAX_GRAD_NORM",
        "1.0"
    )
)

DP_DELTA = float(
    os.environ.get(
        "DP_DELTA",
        "1e-5"
    )
)
DP_ACCOUNTANT = os.environ.get("DP_ACCOUNTANT", "prv").strip().lower()

if USE_DP and (
    DP_NOISE_MULTIPLIER <= 0
    or DP_MAX_GRAD_NORM <= 0
    or not 0 < DP_DELTA < 1
):
    raise ValueError(
        "DP training requires DP_NOISE_MULTIPLIER > 0, "
        "DP_MAX_GRAD_NORM > 0, and 0 < DP_DELTA < 1."
    )

CSV_FILE: Optional[Path] = None
CSV_HEADER = [
    "client", "round", "record_type", "epoch_time_sec", "training_time_sec",
    "payload_size_bytes", "payload_size_mb", "quantized_payload_size_bytes",
    "quantized_payload_size_mb", "compression_ratio", "payload_reduction_percent",
    "accuracy", "loss", "device", "epsilon", "delta", "dp_noise_multiplier",
    "dp_max_grad_norm", "evaluation_time_sec", "client_start_time",
    "client_end_time", "client_wall_clock_time_sec", "global_model_hash_received",
    "model_hash_before_training", "model_hash_after_training",
    "local_update_l2_norm", "local_update_max_abs_difference",
    "model_parameters_changed", "returned_parameters_hash", "dp_batch_count",
    "dp_optimizer_steps", "dp_effective_batch_size", "dp_samples_seen",
    "actual_normal", "actual_pneumonia", "predicted_normal", "predicted_pneumonia",
]


def _configure_run_output(config: dict) -> Path:
    """Choose a run-scoped client CSV and create its header exactly once."""
    run_id = config.get("run_id") or os.environ.get("RUN_ID")
    if (
        not isinstance(run_id, str)
        or not run_id.strip()
        or run_id in (".", "..")
        or Path(run_id).name != run_id
    ):
        raise RuntimeError("The server did not provide a valid run_id for client output.")
    client_results_dir = RUNS_RESULTS_DIR / run_id / "clients"
    client_results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = client_results_dir / f"{CLIENT_NAME}.csv"
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as output:
            csv.writer(output).writerow(CSV_HEADER)
    return csv_path


def _evaluation_loader_for(split: str):
    if split == "validation":
        return validationloader
    if split == "test":
        return testloader
    raise ValueError(f"Unsupported evaluation split: {split}")


# --------------------------------------------------
# Device
# --------------------------------------------------

device = get_device()
print(f"[{CLIENT_NAME}] Using device: {device}")


# --------------------------------------------------
# Model
# --------------------------------------------------

net = ChestCNN().to(device)


# --------------------------------------------------
# Data (Loaded via Manifest Partitions)
# --------------------------------------------------

if "BATCH_SIZE" in os.environ:
    BATCH_SIZE = int(os.environ["BATCH_SIZE"])
elif device.type == "cuda" and not USE_DP:
    BATCH_SIZE = 4
else:
    BATCH_SIZE = 4 if USE_DP else 32
print(f"[{CLIENT_NAME}] Batch size: {BATCH_SIZE}")

if device.type == "cuda" and torch.cuda.is_available():
    torch.cuda.empty_cache()

trainloader, validationloader, testloader = load_hospital_data(
    DATA_PATH,
    batch_size=BATCH_SIZE,
    return_val=True,
    split_seed=SPLIT_SEED,
    train_ratio=TRAIN_RATIO,
    val_ratio=VALIDATION_RATIO,
    test_ratio=TEST_RATIO
)

global_private_net: torch.nn.Module = net
global_privacy_engine: Optional[Any] = None
global_dp_optimizer: Optional[torch.optim.Optimizer] = None
global_dp_trainloader: Optional[Any] = None
_DP_ACTIVE_RUN_ID: Optional[str] = None

if USE_DP:
    from opacus import PrivacyEngine
    import torch.optim as optim
    
    global_privacy_engine = PrivacyEngine(accountant=DP_ACCOUNTANT)
    global_dp_optimizer = optim.Adam(net.parameters(), lr=float(os.environ.get("LEARNING_RATE", "0.001")))
    
    make_private_result = global_privacy_engine.make_private(
        module=net,
        optimizer=global_dp_optimizer,
        data_loader=trainloader,
        noise_multiplier=DP_NOISE_MULTIPLIER,
        max_grad_norm=DP_MAX_GRAD_NORM,
    )

    private_result: Any = make_private_result
    if len(private_result) == 4:
        global_private_net, global_dp_optimizer, global_dp_trainloader, _ = private_result
    else:
        global_private_net, global_dp_optimizer, global_dp_trainloader = private_result
    if getattr(global_private_net, "_module", None) is not net:
        raise RuntimeError(
            "Opacus private model is not connected to the client model instance."
        )

# Wall-clock reference: when this client process started (used for concurrency benchmarking)
_PROCESS_START_WALL = time.perf_counter()
_PROCESS_START_ISO  = datetime.utcnow().isoformat() + "Z"


# --------------------------------------------------
# Helper: Calculate model payload size
# --------------------------------------------------

def calculate_payload_size(parameters):
    total_bytes = 0
    for param in parameters:
        total_bytes += param.nbytes
    return total_bytes


# --------------------------------------------------
# Flower Client
# --------------------------------------------------

class HospitalClient(fl.client.NumPyClient):

    def get_properties(self, config):
        return {"client_name": str(CLIENT_NAME)}

    def get_parameters(self, config):
        return [
            val.cpu().numpy()
            for _, val in net.state_dict().items()
        ]

    def set_parameters(self, parameters):
        params_dict = zip(
            net.state_dict().keys(),
            parameters
        )

        state_dict = OrderedDict({
            k: torch.tensor(v).to(device)
            for k, v in params_dict
        })

        net.load_state_dict(
            state_dict,
            strict=True
        )

    # --------------------------------------------------
    # FIT
    # --------------------------------------------------

    def fit(self, parameters, config):
        global net, CSV_FILE, _DP_ACTIVE_RUN_ID
        CSV_FILE = _configure_run_output(config)
        run_id = str(config.get("run_id"))
        experiment_id = str(config.get("experiment_id", run_id))
        training_mode = str(config.get("training_mode", "warm_start")).lower()
        split_seed = int(config.get("split_seed", os.environ.get("SPLIT_SEED", "42")))
        if split_seed != SPLIT_SEED:
            raise RuntimeError(
                f"Dataset split mismatch for split_seed: server={split_seed}, "
                f"client={SPLIT_SEED}."
            )
        split_config = {
            "train_ratio": TRAIN_RATIO,
            "validation_ratio": VALIDATION_RATIO,
            "test_ratio": TEST_RATIO,
        }
        for key, local_ratio in split_config.items():
            server_ratio = config.get(key, local_ratio)
            if not isinstance(server_ratio, (int, float)) or float(server_ratio) != local_ratio:
                raise RuntimeError(
                    f"Dataset split mismatch for {key}: server={server_ratio}, "
                    f"client={local_ratio}."
                )
        if USE_DP:
            if _DP_ACTIVE_RUN_ID is None:
                _DP_ACTIVE_RUN_ID = run_id
                print(
                    f"[{CLIENT_NAME}] DP accountant: NEW for experiment {run_id}; "
                    "cumulative across local fits"
                )
            elif _DP_ACTIVE_RUN_ID != run_id:
                raise RuntimeError(
                    "A client process cannot reuse its Opacus accountant for a new "
                    "experiment. Restart this client process."
                )
        if bool(config.get("use_dp", USE_DP)) != USE_DP:
            raise RuntimeError(
                f"DP configuration mismatch for {CLIENT_NAME}: server use_dp="
                f"{config.get('use_dp')}, client USE_DP={USE_DP}."
            )
        if bool(config.get("use_quantization", USE_QUANTIZATION)) != USE_QUANTIZATION:
            raise RuntimeError(
                f"Quantization configuration mismatch for {CLIENT_NAME}: server "
                f"use_quantization={config.get('use_quantization')}, "
                f"client USE_QUANTIZATION={USE_QUANTIZATION}."
            )
        if USE_DP:
            expected_dp_values = {
                "dp_noise_multiplier": DP_NOISE_MULTIPLIER,
                "dp_max_grad_norm": DP_MAX_GRAD_NORM,
                "dp_delta": DP_DELTA,
                "dp_accountant": DP_ACCOUNTANT,
            }
            for key, local_value in expected_dp_values.items():
                server_value = config.get(key, local_value)
                if isinstance(local_value, float):
                    matches = (
                        isinstance(server_value, (int, float))
                        and float(server_value) == local_value
                    )
                else:
                    matches = str(server_value).lower() == local_value
                if not matches:
                    raise RuntimeError(
                        f"DP configuration mismatch for {key}: server={server_value}, "
                        f"client={local_value}."
                    )
        configured_batch_size = int(config.get("batch_size", -1))
        if configured_batch_size > 0 and configured_batch_size != BATCH_SIZE:
            raise RuntimeError(
                f"Batch-size mismatch: server={configured_batch_size}, client={BATCH_SIZE}."
            )

        received_model_hash = parameter_hash(parameters)
        self.set_parameters(parameters)
        model_hash_before_training = parameter_hash(net.state_dict())
        if received_model_hash != model_hash_before_training:
            raise RuntimeError("Client model parameters differ from the server payload.")
        initial_local_state = {
            name: value.detach().clone()
            for name, value in net.state_dict().items()
        }
        net.to(device)
        if USE_DP:
            if (
                global_dp_optimizer is None
                or global_dp_trainloader is None
                or global_privacy_engine is None
            ):
                raise RuntimeError("DP training objects were not initialized.")
            global_private_net.to(device)
            private_module = getattr(global_private_net, "_module", None)
            if not isinstance(private_module, torch.nn.Module) or private_module is not net:
                raise RuntimeError(
                    "Global parameters were loaded into a model not connected to "
                    "the Opacus private model."
                )
            if parameter_hash(private_module.state_dict()) != model_hash_before_training:
                raise RuntimeError(
                    "Opacus private model does not contain the received global parameters."
                )

        # ============================================================
        # GET ROUND NUMBER
        # ============================================================
        round_number = config.get("server_round", 0)
        print(f"[{CLIENT_NAME}] Experiment ID: {experiment_id}")
        print(f"[{CLIENT_NAME}] Training mode: {training_mode.upper()}")
        print(f"[{CLIENT_NAME}] Dataset split seed: {split_seed}")
        print(f"[{CLIENT_NAME}] Global model hash received: {received_model_hash}")

        # [EXPERIMENT-ONLY] Simulate exact network dropout at specific round
        if _is_experiment_enabled("NETWORK_DROPOUT_ROUND"):
            dropout_round = int(os.environ["NETWORK_DROPOUT_ROUND"])
            if round_number == dropout_round:
                print(f"[{CLIENT_NAME}] [EXPERIMENT] Simulating network dropout at round {round_number}. Exiting immediately.")
                import sys
                sys.exit(1)

        print("\n" + "=" * 60)
        print(f"[{CLIENT_NAME}] Federated Round {round_number}")
        print("=" * 60)




        # ============================================================
        # TOTAL TRAINING TIMER + CONCURRENCY WALL-CLOCK
        # ============================================================
        total_training_start = time.perf_counter()
        fit_start_iso = datetime.utcnow().isoformat() + "Z"

        # ============================================================
        # TRAINING CONFIGURATION
        # ============================================================
        NUM_EPOCHS = int(config.get("local_epochs", os.environ.get("LOCAL_EPOCHS", "2")))
        LEARNING_RATE = float(config.get("learning_rate", os.environ.get("LEARNING_RATE", "0.001")))
        epoch_times = []
        epsilon = None
        dp_training_stats = {
            "batches": 0,
            "optimizer_steps": 0,
            "effective_batch_size": 0.0,
            "samples_seen": 0,
        }
        
        # --- DACM: Read Recovery Weight from Server ---
        pneumonia_weight = float(config.get("pneumonia_weight", 1.0))
        if pneumonia_weight > 1.0:
            print("\n" + "!" * 60)
            print(f"[{CLIENT_NAME}] DACM RECOVERY ACTIVATED!")
            print(f"[{CLIENT_NAME}] Injecting Pneumonia Loss Weight: {pneumonia_weight:.4f}")
            print("!" * 60 + "\n")

        # ============================================================
        # DIFFERENTIAL PRIVACY TRAINING
        # ============================================================
        if USE_DP:
            print(f"[{CLIENT_NAME}] DP-SGD enabled")
            print(f"[{CLIENT_NAME}] Noise Multiplier: {DP_NOISE_MULTIPLIER}")
            print(f"[{CLIENT_NAME}] Max Gradient Norm: {DP_MAX_GRAD_NORM}")
            print(f"[{CLIENT_NAME}] Delta: {DP_DELTA}")
            print(f"[{CLIENT_NAME}] Privacy accountant: {DP_ACCOUNTANT}")
            print(f"[{CLIENT_NAME}] Local epochs: {NUM_EPOCHS}")
            if (
                global_dp_optimizer is None
                or global_dp_trainloader is None
                or global_privacy_engine is None
            ):
                raise RuntimeError("DP training objects were not initialized.")
            dp_optimizer = global_dp_optimizer
            dp_trainloader = global_dp_trainloader
            privacy_engine = global_privacy_engine
            print(f"[{CLIENT_NAME}] Configured batch size: {BATCH_SIZE}")
            print(f"[{CLIENT_NAME}] Batches per private epoch: {len(dp_trainloader)}")

            # Match the non-DP policy: fresh Adam moments for every federated fit.
            # This leaves Opacus hooks and the cumulative privacy accountant intact.
            dp_optimizer.state.clear()
            print(f"[{CLIENT_NAME}] Previous optimizer state loaded: NO; state reset for this fit")

            epoch_start = time.perf_counter()

            dp_training_stats = train_dp(
                private_net=global_private_net,
                optimizer=dp_optimizer,
                trainloader=dp_trainloader,
                privacy_engine=privacy_engine,
                epochs=NUM_EPOCHS,
                delta=DP_DELTA,
                class_weight=pneumonia_weight,  # Passed DACM weight
                device=device
            )
            epsilon = float(dp_training_stats["epsilon"])

            epoch_end = time.perf_counter()
            epoch_time = (epoch_end - epoch_start)
            epoch_times.append(epoch_time)

            print(f"[{CLIENT_NAME}] DP Training: {NUM_EPOCHS} epochs | {epoch_time:.2f} sec")
            print(
                f"[{CLIENT_NAME}] DP batches={dp_training_stats['batches']}, "
                f"optimizer_steps={dp_training_stats['optimizer_steps']}, "
                f"effective_batch_size={dp_training_stats['effective_batch_size']:.2f}, "
                f"samples={dp_training_stats['samples_seen']}"
            )
            print(
                f"[{CLIENT_NAME}] Cumulative privacy expenditure: "
                f"epsilon={epsilon:.6f}, delta={DP_DELTA}"
            )

        # ============================================================
        # NORMAL TRAINING
        # ============================================================
        else:
            # Reset optimizer state at every fit to match the DP client policy.
            optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
            for epoch in range(NUM_EPOCHS):
                epoch_start = time.perf_counter()

                train(
                    net,
                    trainloader,
                    epochs=1,
                    class_weight=pneumonia_weight,  # Passed DACM weight
                    device=device,
                    optimizer=optimizer
                )

                epoch_end = time.perf_counter()
                epoch_time = (epoch_end - epoch_start)
                epoch_times.append(epoch_time)

                print(f"[{CLIENT_NAME}] Epoch {epoch + 1}/{NUM_EPOCHS}: {epoch_time:.2f} sec")

        model_hash_after_training = parameter_hash(net.state_dict())
        update_l2_norm, update_max_abs, parameters_changed = parameter_update_statistics(
            initial_local_state,
            net.state_dict(),
        )
        print(
            f"[{CLIENT_NAME}] Local update: changed={parameters_changed}, "
            f"L2={update_l2_norm:.8g}, max_abs={update_max_abs:.8g}, "
            f"before={model_hash_before_training}, after={model_hash_after_training}"
        )

        # ============================================================
        # TOTAL TRAINING TIME
        # ============================================================
        # [EXPERIMENT-ONLY] Inject artificial delays if configured
        delay_sec = 0.0
        if _is_experiment_enabled("NONSTATIONARY_DELAYS"):
            ns_delays_str = os.environ["NONSTATIONARY_DELAYS"]
            # format: "1:10,2:50,3:30"
            for pair in ns_delays_str.split(","):
                if ":" in pair:
                    r_str, d_str = pair.split(":")
                    if int(r_str.strip()) == round_number:
                        delay_sec = float(d_str.strip())
                        break
        elif _is_experiment_enabled("ARTIFICIAL_DELAY_SEC"):
            delay_sec = float(os.environ["ARTIFICIAL_DELAY_SEC"])

        if delay_sec > 0:
            print(f"[{CLIENT_NAME}] [EXPERIMENT] Injecting artificial delay of {delay_sec} seconds...")
            time.sleep(delay_sec)
        total_training_end = time.perf_counter()
        total_training_time = (total_training_end - total_training_start)
        
        # ============================================================
        # DACM: CALCULATE CLASS DISTRIBUTION COUNTS (METADATA ONLY)
        # ============================================================
        from dacm import get_client_class_counts
        counts_meta = get_client_class_counts(CLIENT_NAME, trainloader=trainloader)
        normal_count = counts_meta["NORMAL"]
        pneumonia_count = counts_meta["PNEUMONIA"]
        print(f"[{CLIENT_NAME}] Local Distribution - Normal: {normal_count}, Pneumonia: {pneumonia_count}, Total: {counts_meta['TOTAL']}")

        # ============================================================
        # GET FP32 PARAMETERS
        # ============================================================
        fp32_parameters = self.get_parameters(config={})

        # ============================================================
        # CALCULATE FP32 PAYLOAD
        # ============================================================
        original_payload_bytes = calculate_payload_size(fp32_parameters)
        original_payload_mb = (original_payload_bytes / (1024 * 1024))

        # ============================================================
        # INT8 QUANTIZATION
        # ============================================================
        # Prefer server's round config, falling back to local USE_QUANTIZATION
        client_use_quant = config.get("use_quantization", USE_QUANTIZATION)
        if isinstance(client_use_quant, str):
            client_use_quant = client_use_quant.lower() in ("1", "true")
        else:
            client_use_quant = bool(client_use_quant)

        if client_use_quant:
            (
                quantized_parameters,
                quantized_payload_bytes,
                quantized_payload_mb,
                compression_ratio,
                reduction_percent
            ) = quantize_parameters(fp32_parameters)
        else:
            quantized_parameters = fp32_parameters
            quantized_payload_bytes = original_payload_bytes
            quantized_payload_mb = original_payload_mb
            compression_ratio = 1.0
            reduction_percent = 0.0
        returned_parameters = (
            quantized_parameters
            if client_use_quant
            else fp32_parameters
        )
        returned_parameters_hash = parameter_hash(returned_parameters)

        # ============================================================
        # PRINT RESULTS
        # ============================================================
        print(f"[{CLIENT_NAME}] Total Training Time: {total_training_time:.2f} sec")
        print(f"[{CLIENT_NAME}] FP32 Payload Size: {original_payload_mb:.4f} MB")
        print(f"[{CLIENT_NAME}] INT8 Payload Size: {quantized_payload_mb:.4f} MB")
        print(f"[{CLIENT_NAME}] Compression Ratio: {compression_ratio:.2f}x")
        print(f"[{CLIENT_NAME}] Payload Reduction: {reduction_percent:.2f}%")

        # ============================================================
        # CONCURRENCY WALL-CLOCK MEASUREMENT
        # ============================================================
        fit_end_iso = datetime.utcnow().isoformat() + "Z"
        # Wall-clock time from process start to end of this fit() call
        client_wall_clock_time = time.perf_counter() - _PROCESS_START_WALL

        # ============================================================
        # SAVE TRAINING RECORD
        # ============================================================
        if CSV_FILE is None:
            raise RuntimeError("Run-scoped client output was not initialized.")
        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for epoch_time in epoch_times:
                row = [
                    CLIENT_NAME,                                # client
                    round_number,                               # round
                    "training",                                 # record_type
                    epoch_time,                                 # epoch_time_sec
                    total_training_time,                        # training_time_sec
                    original_payload_bytes,                     # payload_size_bytes
                    original_payload_mb,                        # payload_size_mb
                    quantized_payload_bytes,                    # quantized_payload_size_bytes
                    quantized_payload_mb,                       # quantized_payload_size_mb
                    compression_ratio,                          # compression_ratio
                    reduction_percent,                          # payload_reduction_percent
                    "",                                         # accuracy
                    "",                                         # loss
                    str(device),                                # device
                    epsilon if epsilon is not None else "",     # epsilon
                    DP_DELTA if USE_DP else "",                 # delta
                    DP_NOISE_MULTIPLIER if USE_DP else "",      # dp_noise_multiplier
                    DP_MAX_GRAD_NORM if USE_DP else "",         # dp_max_grad_norm
                    "",                                         # evaluation_time_sec
                    fit_start_iso,                              # client_start_time
                    fit_end_iso,                                # client_end_time
                    round(client_wall_clock_time, 4)            # client_wall_clock_time_sec
                ]
                row.extend([
                    received_model_hash,
                    model_hash_before_training,
                    model_hash_after_training,
                    update_l2_norm,
                    update_max_abs,
                    parameters_changed,
                    returned_parameters_hash,
                    dp_training_stats["batches"],
                    dp_training_stats["optimizer_steps"],
                    dp_training_stats["effective_batch_size"],
                    dp_training_stats["samples_seen"],
                    "", "", "", "",
                ])
                writer.writerow(row)

        # ============================================================
        # RETURN TO FLOWER SERVER
        # ============================================================
        return (
            returned_parameters,
            len(trainloader.dataset),
            {
                # Training information
                "training_time": float(total_training_time),
                "client_name": str(CLIENT_NAME),
                "training_duration": float(total_training_time),
                "is_quantized": bool(client_use_quant),

                # FP32 communication
                "payload_size_mb": float(original_payload_mb),

                # INT8 communication
                "quantized_payload_mb": float(quantized_payload_mb),

                # Compression
                "compression_ratio": float(compression_ratio),
                "payload_reduction_percent": float(reduction_percent),

                # Differential Privacy
                "epsilon": float(epsilon) if epsilon is not None else -1.0,
                "delta": float(DP_DELTA) if USE_DP else -1.0,
                "dp_noise_multiplier": float(DP_NOISE_MULTIPLIER) if USE_DP else 0.0,
                "dp_max_grad_norm": float(DP_MAX_GRAD_NORM) if USE_DP else 0.0,
                "global_model_hash_received": received_model_hash,
                "model_hash_before_training": model_hash_before_training,
                "model_hash_after_training": model_hash_after_training,
                "local_update_l2_norm": float(update_l2_norm),
                "local_update_max_abs_difference": float(update_max_abs),
                "model_parameters_changed": bool(parameters_changed),
                "returned_parameters_hash": returned_parameters_hash,
                "dp_batch_count": int(dp_training_stats["batches"]),
                "dp_optimizer_steps": int(dp_training_stats["optimizer_steps"]),
                "dp_effective_batch_size": float(dp_training_stats["effective_batch_size"]),
                "dp_samples_seen": int(dp_training_stats["samples_seen"]),
                
                # ---> DACM METADATA <---
                "normal_count": float(normal_count),
                "pneumonia_count": float(pneumonia_count)
            }
        )

    # --------------------------------------------------
    # EVALUATE (Round-Wise Validation Partition Only)
    # --------------------------------------------------

    def evaluate(self, parameters, config):
        global CSV_FILE
        CSV_FILE = _configure_run_output(config)
        self.set_parameters(parameters)
        round_number = config.get("server_round", 0)
        evaluation_split_value = config.get("evaluation_split", "validation")
        if not isinstance(evaluation_split_value, str):
            raise TypeError("evaluation_split must be a string.")
        evaluation_split = evaluation_split_value
        evaluation_mode = config.get("evaluation_mode", "validation")
        evaluation_start = time.perf_counter()

        evaluation_loader = _evaluation_loader_for(evaluation_split)
        metrics = evaluate_metrics(net, evaluation_loader, device=device)
        loss = metrics["loss"]
        accuracy = metrics["accuracy"]
        f1 = metrics["f1"]
        precision = metrics["precision"]
        recall = metrics["recall"]
        if metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"] != metrics["total"]:
            raise RuntimeError("Evaluation confusion matrix does not match sample count.")
        if metrics["actual_normal"] == 0 or metrics["actual_pneumonia"] == 0:
            print(f"[{CLIENT_NAME}] WARNING: {evaluation_split} partition is missing a class.")
        if metrics["predicted_normal"] == 0 or metrics["predicted_pneumonia"] == 0:
            print(f"[{CLIENT_NAME}] WARNING: model predicts only one class on {evaluation_split}.")

        evaluation_time = (time.perf_counter() - evaluation_start)

        print(
            f"[{CLIENT_NAME}] "
            f"{evaluation_mode} (round {round_number}) -> "
            f"Loss: {loss:.4f}, "
            f"Accuracy: {accuracy:.4f}, "
            f"F1: {f1:.4f}, "
            f"Precision: {precision:.4f}, "
            f"Recall: {recall:.4f} "
            f"(TP={metrics['tp']}, TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']})"
        )

        # Save evaluation result
        if CSV_FILE is None:
            raise RuntimeError("Run-scoped client output was not initialized.")
        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            row = [
                CLIENT_NAME,            # client
                round_number,           # round
                "evaluation",           # record_type
                "",                     # epoch_time_sec
                "",                     # training_time_sec
                "",                     # payload_size_bytes
                "",                     # payload_size_mb
                "",                     # quantized_payload_size_bytes
                "",                     # quantized_payload_size_mb
                "",                     # compression_ratio
                "",                     # payload_reduction_percent
                float(accuracy),        # accuracy
                float(loss),            # loss
                str(device),            # device
                "",                     # epsilon
                "",                     # delta
                "",                     # dp_noise_multiplier
                "",                     # dp_max_grad_norm
                float(evaluation_time)  # evaluation_time_sec
            ]
            row.extend(
                [""] * (len(CSV_HEADER) - len(row) - 4)
                + [
                    metrics["actual_normal"],
                    metrics["actual_pneumonia"],
                    metrics["predicted_normal"],
                    metrics["predicted_pneumonia"],
                ]
            )
            writer.writerow(row)

        return (
            float(loss),
            len(evaluation_loader.dataset),
            {
                "accuracy":         float(accuracy),
                "loss":             float(loss),
                "f1":               float(f1),
                "precision":        float(precision),
                "recall":           float(recall),
                "evaluation_time":  float(evaluation_time),
                "client_name":      str(CLIENT_NAME),
                "correct":          int(metrics["correct"]),
                "total":            int(metrics["total"]),
                "sample_count":     int(metrics["sample_count"]),
                "tp":               int(metrics["tp"]),
                "tn":               int(metrics["tn"]),
                "fp":               int(metrics["fp"]),
                "fn":               int(metrics["fn"]),
                "loss_sum":         float(metrics["loss_sum"]),
                "actual_normal":    int(metrics["actual_normal"]),
                "actual_pneumonia": int(metrics["actual_pneumonia"]),
                "predicted_normal": int(metrics["predicted_normal"]),
                "predicted_pneumonia": int(metrics["predicted_pneumonia"]),
                "evaluation_split": str(evaluation_split)
            }
        )

# --------------------------------------------------
# Start Client
# --------------------------------------------------

if __name__ == "__main__":
    fl.client.start_client(
        server_address=SERVER_ADDRESS,
        client=HospitalClient().to_client(),
        grpc_max_message_length=1024*1024*1024
    )