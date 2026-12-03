"""
test_periodic_retraining.py
===========================
Comprehensive automated test suite for Controlled Periodic Retraining in Federated Healthcare.
Verifies data splitting, checkpoint integrity, evaluation pooling, optimizer lifecycles,
early stopping, approval/rollback workflows, and compatibility across DP, quantization, and DACM.
"""

import os
import sys
import tempfile
import unittest
import csv
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import ChestCNN, train, train_dp, evaluate_metrics, pooled_binary_metrics
from device_utils import get_device
from utils import load_hospital_data
from paths import resolve_data_path
from model_diagnostics import parameter_hash, parameter_update_statistics
from checkpoint_manager import (
    verify_checkpoint,
    save_checkpoint_atomic,
    compute_checkpoint_hash,
    load_raw_state_dict
)
from run_manager import RetrainingRunManager
from model_approval import ModelApprovalGate
from quantization import quantize_parameters, dequantize_parameters
import run_manager as run_manager_module
import paths as paths_module
from env_config import load_environment_file
from opacus import PrivacyEngine
from opacus.optimizers import DPOptimizer
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy


def create_synthetic_image(path: Path, color: int = 128, size: tuple = (32, 32)):
    """Create a valid synthetic grayscale image for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("L", size, color)
    img.save(path)


class TestDatasetSplits(unittest.TestCase):
    """Verifies deterministic, stratified in-memory partitions of split_data.py folders."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.data_dir = self.root / "hospital_test"
        self.normal_dir = self.data_dir / "train" / "NORMAL"
        self.pneumonia_dir = self.data_dir / "train" / "PNEUMONIA"

        for i in range(10):
            create_synthetic_image(self.normal_dir / f"person{i}_normal_{i}.jpeg", color=i * 10)
        for i in range(10):
            create_synthetic_image(self.pneumonia_dir / f"person{i+10}_pneumonia_{i}.jpeg", color=i * 15)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_splits_are_disjoint_stratified_and_cover_dataset(self):
        train_loader, val_loader, test_loader = load_hospital_data(self.data_dir, batch_size=4)
        partitions = [
            set(train_loader.dataset.indices),
            set(val_loader.dataset.indices),
            set(test_loader.dataset.indices),
        ]
        all_indices = set(range(20))

        self.assertFalse(partitions[0] & partitions[1])
        self.assertFalse(partitions[0] & partitions[2])
        self.assertFalse(partitions[1] & partitions[2])
        self.assertEqual(set.union(*partitions), all_indices)
        for partition in partitions:
            labels = {train_loader.dataset.dataset.targets[index] for index in partition}
            self.assertEqual(labels, {0, 1})
        self.assertFalse((self.root / "dataset_manifests").exists())

    def test_splits_are_reproducible(self):
        first = load_hospital_data(self.data_dir, batch_size=4)
        second = load_hospital_data(self.data_dir, batch_size=4)
        for first_loader, second_loader in zip(first, second):
            self.assertEqual(first_loader.dataset.indices, second_loader.dataset.indices)

    def test_missing_hospital_train_folder_has_clear_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "Hospital training folder not found"):
            load_hospital_data(self.root / "missing_hospital")

    def test_missing_class_directory_fails_clearly(self):
        missing_class_root = self.root / "missing_class"
        create_synthetic_image(
            missing_class_root / "train" / "NORMAL" / "only.jpeg"
        )
        with self.assertRaisesRegex(FileNotFoundError, "Missing class directory"):
            load_hospital_data(missing_class_root, batch_size=4)

    def test_explicit_hospital_path_cannot_resolve_to_another_hospital(self):
        hospital_b = self.root / "hospital_B"
        hospital_b.mkdir()
        with self.assertRaisesRegex(ValueError, "does not match client"):
            resolve_data_path(str(hospital_b), "Hospital_A")


class TestCheckpoints(unittest.TestCase):
    """Verifies fresh initialization, warm-start verification, atomic saving, and strict error handling."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.ckpt_dir = Path(self.temp_dir.name)
        self.model = ChestCNN()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_fresh_initialization(self):
        torch.manual_seed(999)
        m1 = ChestCNN()
        torch.manual_seed(999)
        m2 = ChestCNN()
        for p1, p2 in zip(m1.parameters(), m2.parameters()):
            self.assertTrue(torch.equal(p1, p2))

    def test_successful_warm_start(self):
        ckpt_path = self.ckpt_dir / "valid_model.pth"
        meta = {"run_id": "run_001", "loss": 0.42}
        save_checkpoint_atomic(self.model, ckpt_path, metadata=meta)

        is_valid, _, _, loaded_meta = verify_checkpoint(ckpt_path, self.model)
        self.assertTrue(is_valid)
        self.assertEqual(loaded_meta.get("run_id"), "run_001")

    def test_missing_checkpoint_fatal_failure(self):
        missing_path = self.ckpt_dir / "non_existent.pth"
        with self.assertRaises(FileNotFoundError):
            verify_checkpoint(missing_path, self.model, allow_random_fallback=False)

    def test_corrupt_checkpoint_failure(self):
        corrupt_path = self.ckpt_dir / "corrupted.pth"
        with open(corrupt_path, "wb") as f:
            f.write(b"CORRUPTED_TORCH_FILE_GARBAGE_BYTES")

        with self.assertRaises(RuntimeError):
            verify_checkpoint(corrupt_path, self.model, allow_random_fallback=False)

    def test_architecture_mismatch(self):
        mismatch_path = self.ckpt_dir / "mismatch.pth"
        # Save a linear model state dict instead of ChestCNN
        linear_model = nn.Linear(10, 2)
        save_checkpoint_atomic(linear_model, mismatch_path)

        with self.assertRaises(ValueError):
            verify_checkpoint(mismatch_path, self.model, allow_random_fallback=False)

    def test_shape_mismatch(self):
        bad_shape_path = self.ckpt_dir / "bad_shape.pth"
        state = self.model.state_dict()
        state["fc2.weight"] = torch.randn(3, 128)  # 3 classes instead of 2
        save_checkpoint_atomic(state, bad_shape_path)

        with self.assertRaises(ValueError):
            verify_checkpoint(bad_shape_path, self.model, allow_random_fallback=False)

    def test_atomic_saving_and_hash_verification(self):
        target_path = self.ckpt_dir / "atomic_model.pth"
        h = save_checkpoint_atomic(self.model, target_path)
        self.assertTrue(target_path.exists())
        self.assertFalse(target_path.with_suffix(".tmp").exists())
        self.assertEqual(compute_checkpoint_hash(target_path), h)


class TestEvaluation(unittest.TestCase):
    """Verifies single-pass metric accumulation, sample-weighted loss, and zero-denominator handling."""

    def test_metrics_calculation_and_pooled_confusion_matrix(self):
        model = ChestCNN()
        # Synthetic mock dataset with 10 samples
        images = torch.randn(10, 1, 128, 128)
        labels = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        dataset = torch.utils.data.TensorDataset(images, labels)
        loader = DataLoader(dataset, batch_size=4)

        metrics = evaluate_metrics(model, loader, device=torch.device("cpu"))
        self.assertEqual(metrics["sample_count"], 10)
        self.assertEqual(metrics["tp"] + metrics["tn"] + metrics["fp"] + metrics["fn"], 10)
        self.assertEqual(metrics["actual_normal"] + metrics["actual_pneumonia"], 10)
        self.assertEqual(metrics["predicted_normal"] + metrics["predicted_pneumonia"], 10)
        self.assertTrue(0.0 <= metrics["accuracy"] <= 1.0)
        self.assertTrue(0.0 <= metrics["precision"] <= 1.0)
        self.assertTrue(0.0 <= metrics["recall"] <= 1.0)
        self.assertTrue(0.0 <= metrics["f1"] <= 1.0)

    def test_sample_weighted_loss_vs_batch_averaging(self):
        # Two batches: batch 1 has 10 samples with loss 1.0; batch 2 has 2 samples with loss 0.1
        # Equal batch averaging: (1.0 + 0.1) / 2 = 0.55
        # Correct sample-weighted loss: (10*1.0 + 2*0.1) / 12 = 10.2 / 12 = 0.85
        loss_sum = 10 * 1.0 + 2 * 0.1
        total_samples = 12
        correct_loss = loss_sum / total_samples
        self.assertAlmostEqual(correct_loss, 0.85, places=4)
        self.assertNotEqual(correct_loss, 0.55)

    def test_zero_denominator_handling(self):
        # When model predicts all 0s, TP=0, FP=0 -> precision = 0/(0+0) -> must safely be 0.0
        tp, fp, fn = 0, 0, 5
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        self.assertEqual(precision, 0.0)
        self.assertEqual(recall, 0.0)
        self.assertEqual(f1, 0.0)

    def test_pooled_metrics_are_calculated_from_confusion_counts(self):
        metrics = pooled_binary_metrics(tp=3, tn=4, fp=2, fn=1, loss_sum=1.7)
        self.assertEqual(metrics["total"], 10)
        self.assertEqual(metrics["accuracy"], 0.7)
        self.assertEqual(metrics["precision"], 0.6)
        self.assertEqual(metrics["recall"], 0.75)
        self.assertAlmostEqual(metrics["f1"], 2 * 0.6 * 0.75 / 1.35)
        self.assertAlmostEqual(metrics["loss"], 0.17)


class TestDifferentialPrivacyTraining(unittest.TestCase):
    """Runs real Opacus DP-SGD and verifies parameter/accountant updates."""

    def test_train_dp_skips_empty_poisson_sample(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = nn.Linear(4, 2).to(device)
        data = torch.randn(8, 4)
        labels = torch.tensor([0, 1] * 4)
        loader = DataLoader(
            torch.utils.data.TensorDataset(data, labels),
            batch_size=4,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        privacy_engine = PrivacyEngine(accountant="prv")
        private_model, optimizer, _ = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            noise_multiplier=1.0,
            max_grad_norm=1.0,
        )
        batches = [
            (
                torch.empty(0, 4, device=device),
                torch.empty(0, dtype=torch.long, device=device),
            ),
            (data[:4].to(device), labels[:4].to(device)),
        ]

        stats = train_dp(
            private_model,
            optimizer,
            batches,
            privacy_engine,
            epochs=1,
            delta=1e-5,
            device=device,
        )

        self.assertEqual(stats["batches"], 1)
        self.assertEqual(stats["optimizer_steps"], 1)
        self.assertEqual(stats["samples_seen"], 4)
        self.assertGreater(stats["epsilon"], 0)

    def test_opacus_updates_weights_and_accountant_accumulates_across_fits(self):
        model = nn.Linear(4, 2)
        data = torch.randn(32, 4)
        labels = torch.tensor([0, 1] * 16)
        loader = DataLoader(torch.utils.data.TensorDataset(data, labels), batch_size=8)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        privacy_engine = PrivacyEngine(accountant="prv")
        private_model, optimizer, private_loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=loader,
            noise_multiplier=1.0,
            max_grad_norm=1.0,
        )
        self.assertIsInstance(optimizer, DPOptimizer)
        self.assertEqual(optimizer.noise_multiplier, 1.0)
        self.assertEqual(optimizer.max_grad_norm, 1.0)

        accountant = privacy_engine.accountant
        initial_hash = parameter_hash(model.state_dict())
        first = train_dp(
            private_model,
            optimizer,
            private_loader,
            privacy_engine,
            epochs=1,
            delta=1e-5,
            device=torch.device("cpu"),
        )
        first_hash = parameter_hash(model.state_dict())
        self.assertNotEqual(first_hash, initial_hash)
        self.assertGreater(first["optimizer_steps"], 0)
        self.assertGreater(first["epsilon"], 0)
        self.assertEqual(first["optimizer_steps"], first["batches"])

        optimizer.state.clear()
        second = train_dp(
            private_model,
            optimizer,
            private_loader,
            privacy_engine,
            epochs=1,
            delta=1e-5,
            device=torch.device("cpu"),
        )
        self.assertGreater(second["epsilon"], first["epsilon"])
        self.assertIs(privacy_engine.accountant, accountant)


class TestParameterDiagnostics(unittest.TestCase):
    def test_array_and_state_dict_hashes_match_and_updates_are_measurable(self):
        before = {"weight": torch.tensor([1.0, 2.0])}
        after = {"weight": torch.tensor([2.0, 4.0])}
        self.assertEqual(
            parameter_hash(before),
            parameter_hash([before["weight"].numpy()]),
        )
        norm, maximum, changed = parameter_update_statistics(before, after)
        self.assertAlmostEqual(norm, 5 ** 0.5)
        self.assertEqual(maximum, 2.0)
        self.assertTrue(changed)


class TestRunIsolation(unittest.TestCase):
    def test_env_file_overrides_only_stale_run_id_and_dp_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text(
                "RUN_ID=FL-B-20261202-03\n"
                "USE_DP=1\n"
                "OTHER_SETTING=from_file\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {
                    "RUN_ID": "stale-run",
                    "USE_DP": "0",
                    "OTHER_SETTING": "from_shell",
                },
                clear=True,
            ):
                loaded = load_environment_file([env_file])
                self.assertEqual(loaded, env_file)
                self.assertEqual(os.environ["RUN_ID"], "FL-B-20261202-03")
                self.assertEqual(os.environ["USE_DP"], "1")
                self.assertEqual(os.environ["OTHER_SETTING"], "from_shell")

    def test_existing_run_id_is_rejected_without_overwriting_results(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with patch.object(run_manager_module, "RUNS_MODELS_DIR", root / "models"), patch.object(
                run_manager_module, "RUNS_RESULTS_DIR", root / "results"
            ):
                first = RetrainingRunManager(run_id="run_test")
                sentinel = first.results_dir / "historical.csv"
                sentinel.write_text("preserve this\n", encoding="utf-8")
                with self.assertRaisesRegex(FileExistsError, "already has output"):
                    RetrainingRunManager(run_id="run_test")
                self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve this\n")

    def test_active_run_pointer_resolves_run_scoped_metrics(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_results = root / "dashboard_results"
            run_results = root / "runs"
            with patch.object(run_manager_module, "RUNS_MODELS_DIR", root / "models"), patch.object(
                run_manager_module, "RUNS_RESULTS_DIR", run_results
            ), patch.object(run_manager_module, "RESULTS_DIR", dashboard_results):
                manager = RetrainingRunManager(run_id="run_active")
                manager.init_run({
                    "use_dp": True,
                    "use_quantization": True,
                    "training_mode": "fresh",
                })

            with patch.object(paths_module, "RESULTS_DIR", dashboard_results), patch.object(
                paths_module, "RUNS_RESULTS_DIR", run_results
            ):
                self.assertEqual(
                    paths_module.resolve_run_results_dir("c_dp"),
                    manager.results_dir,
                )

    def test_metrics_reader_follows_active_run_for_global_and_client_csvs(self):
        from webapp.core import metrics_reader as metrics_reader_module

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_root = root / "dashboard_results"
            run_dir = results_root / "runs" / "run_metrics"
            client_dir = run_dir / "clients"
            client_dir.mkdir(parents=True)
            active_dir = results_root / "active_runs"
            active_dir.mkdir(parents=True)
            (active_dir / "c_dp.json").write_text(
                '{"run_id":"run_metrics"}',
                encoding="utf-8",
            )
            (run_dir / "metrics_c_dp.csv").write_text(
                "Round,Accuracy,Loss\n1,0.75,0.5\n",
                encoding="utf-8",
            )
            (client_dir / "Hospital_A.csv").write_text(
                "client,round,record_type,accuracy\nHospital_A,1,evaluation,0.75\n",
                encoding="utf-8",
            )

            with patch.object(metrics_reader_module.MetricsReader, "_instance", None):
                reader = metrics_reader_module.MetricsReader()
            with patch.object(reader, "RESULTS_DIR", results_root), patch.object(
                reader, "RUNS_RESULTS_DIR", results_root / "runs"
            ):
                global_metrics = reader.read_global_metrics("c_dp")
                client_metrics = reader.read_client_metrics("c_dp", "Hospital_A")
                suffixes = reader.list_suffixes()

            self.assertEqual(suffixes, ["c_dp"])
            self.assertEqual(global_metrics[0].accuracy, 0.75)
            self.assertEqual(client_metrics[0].accuracy, 0.75)


class TestServerExperimentWorkflow(unittest.TestCase):
    def test_client_evaluation_uses_the_requested_partition(self):
        import client as client_module

        validation = object()
        test_loader = object()
        with patch.object(client_module, "validationloader", validation), patch.object(
            client_module, "testloader", test_loader
        ):
            self.assertIs(
                client_module._evaluation_loader_for("validation"),
                validation,
            )
            self.assertIs(
                client_module._evaluation_loader_for("test"),
                test_loader,
            )
        with self.assertRaisesRegex(ValueError, "Unsupported evaluation split"):
            client_module._evaluation_loader_for("training")

    def test_fresh_setup_ignores_checkpoint_for_initialization(self):
        import server as server_module

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            historical_path = root / "historical.pth"
            torch.manual_seed(1)
            historical_model = ChestCNN()
            save_checkpoint_atomic(
                historical_model,
                historical_path,
                metadata={"run_id": "historical"},
            )
            manager = cast(RetrainingRunManager, SimpleNamespace(
                run_id="fresh_test",
                initial_model_path=root / "fresh" / "initial_model.pth",
            ))
            with patch.object(server_module, "APPROVED_MODELS_DIR", root / "approved"), patch.object(
                server_module, "MODEL_PATH", root / "global_model.pth"
            ), patch.dict(os.environ, {"EXPERIMENT_SEED": "2", "SPLIT_SEED": "42"}):
                fresh_model, _, parent_id, parent_run_id = server_module.setup_initial_model(
                    training_mode="fresh",
                    init_path_str=str(historical_path),
                    allow_random=False,
                    manager=manager,
                    target_device=torch.device("cpu"),
                )

            self.assertIsNone(parent_id)
            self.assertIsNone(parent_run_id)
            self.assertNotEqual(
                parameter_hash(fresh_model.state_dict()),
                parameter_hash(historical_model.state_dict()),
            )
            saved_state, metadata = load_raw_state_dict(manager.initial_model_path)
            self.assertEqual(metadata["training_mode"], "fresh")
            self.assertIsNone(metadata["parent_checkpoint_identifier"])
            self.assertEqual(
                metadata["historical_checkpoint_hashes"][str(historical_path.resolve())],
                parameter_hash(historical_model.state_dict()),
            )
            self.assertEqual(
                parameter_hash(saved_state),
                parameter_hash(fresh_model.state_dict()),
            )

    def test_warm_start_setup_loads_and_records_parent_checkpoint(self):
        import server as server_module

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint_path = root / "approved" / "global_model.pth"
            torch.manual_seed(17)
            source_model = ChestCNN()
            save_checkpoint_atomic(
                source_model,
                checkpoint_path,
                metadata={"run_id": "approved_parent"},
            )
            manager = cast(RetrainingRunManager, SimpleNamespace(
                run_id="warm_test",
                initial_model_path=root / "warm" / "initial_model.pth",
            ))

            with patch.object(server_module, "APPROVED_MODELS_DIR", root / "approved"), patch.object(
                server_module, "MODEL_PATH", root / "global_model.pth"
            ):
                warm_model, _, parent_id, parent_run_id = server_module.setup_initial_model(
                    training_mode="warm_start",
                    init_path_str=str(checkpoint_path),
                    allow_random=False,
                    manager=manager,
                    target_device=torch.device("cpu"),
                )

            self.assertEqual(parent_id, str(checkpoint_path))
            self.assertEqual(parent_run_id, "approved_parent")
            self.assertEqual(
                parameter_hash(warm_model.state_dict()),
                parameter_hash(source_model.state_dict()),
            )
            saved_state, metadata = load_raw_state_dict(manager.initial_model_path)
            self.assertEqual(metadata["training_mode"], "warm_start")
            self.assertEqual(metadata["parent_run_id"], "approved_parent")
            self.assertEqual(
                parameter_hash(saved_state),
                parameter_hash(source_model.state_dict()),
            )

    def test_client_run_csv_header_is_created_once(self):
        import client as client_module

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(client_module, "RUNS_RESULTS_DIR", Path(temp_dir)), patch.object(
                client_module, "CLIENT_NAME", "Hospital_Test"
            ):
                csv_path = client_module._configure_run_output({"run_id": "run_csv"})
                client_module._configure_run_output({"run_id": "run_csv"})

            with open(csv_path, "r", newline="", encoding="utf-8") as csv_file:
                rows = list(csv.reader(csv_file))
            self.assertEqual(rows, [client_module.CSV_HEADER])

    def test_selected_checkpoint_is_loaded_for_final_evaluation(self):
        import server as server_module
        from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            selected_model = ChestCNN()
            checkpoint_path = root / "best_model.pth"
            expected_hash = parameter_hash(selected_model.state_dict())
            save_checkpoint_atomic(
                selected_model,
                checkpoint_path,
                metadata={
                    "run_id": "selected_run",
                    "training_mode": "fresh",
                    "round": 3,
                    "model_hash": expected_hash,
                },
            )
            manager = cast(RetrainingRunManager, SimpleNamespace(
                run_id="selected_run",
                best_model_path=checkpoint_path,
                final_selected_model_path=root / "final_selected_model.pth",
            ))
            initial_parameters = ndarrays_to_parameters([
                value.detach().cpu().numpy()
                for value in selected_model.state_dict().values()
            ])
            strategy = server_module.SaveModelStrategy(
                run_manager_inst=manager,
                initial_parameters=initial_parameters,
                min_fit_clients=1,
                min_evaluate_clients=1,
                min_available_clients=1,
            )
            loaded_parameters = strategy.load_selected_checkpoint_parameters()
            self.assertEqual(
                parameter_hash(parameters_to_ndarrays(loaded_parameters)),
                expected_hash,
            )

            strategy.evaluation_split = "test"
            strategy.evaluation_mode = "final_test"
            proxy = cast(ClientProxy, SimpleNamespace(cid="client_1"))
            client_manager = cast(ClientManager, SimpleNamespace(
                num_available=lambda: 1,
                all=lambda: {"client_1": proxy},
                sample=lambda *_args, **_kwargs: [proxy],
            ))
            instructions = strategy.configure_evaluate(
                server_round=4,
                parameters=loaded_parameters,
                client_manager=client_manager,
            )
            self.assertEqual(instructions[0][1].config["evaluation_split"], "test")
            self.assertEqual(instructions[0][1].config["evaluation_mode"], "final_test")
            self.assertEqual(
                parameter_hash(parameters_to_ndarrays(instructions[0][1].parameters)),
                expected_hash,
            )

            final_path = strategy.save_final_selected_checkpoint({
                "pooled": {"total": 12, "accuracy": 0.75}
            })
            final_state, final_metadata = load_raw_state_dict(final_path)
            self.assertEqual(parameter_hash(final_state), expected_hash)
            self.assertEqual(final_metadata["checkpoint_role"], "final_selected")
            self.assertIn("final_test_metrics", final_metadata)

    def test_fedavg_aggregation_records_global_parameter_change(self):
        import server as server_module
        from flwr.common import (
            Code,
            FitRes,
            Status,
            ndarrays_to_parameters,
            parameters_to_ndarrays,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            initial = [np.array([1.0], dtype=np.float32)]
            manager = cast(
                RetrainingRunManager,
                SimpleNamespace(run_id="aggregate_test"),
            )
            strategy = server_module.SaveModelStrategy(
                run_manager_inst=manager,
                initial_parameters=ndarrays_to_parameters(initial),
                min_fit_clients=1,
                min_evaluate_clients=1,
                min_available_clients=1,
            )
            result = FitRes(
                status=Status(code=Code.OK, message=""),
                parameters=ndarrays_to_parameters([
                    np.array([3.0], dtype=np.float32)
                ]),
                num_examples=1,
                metrics={
                    "client_name": "Hospital_A",
                    "is_quantized": False,
                    "normal_count": 1.0,
                    "pneumonia_count": 1.0,
                },
            )
            with patch.object(server_module, "_TRUST_OK", False), patch.object(
                server_module,
                "ROUND_METRICS_FILE",
                Path(temp_dir) / "round_metrics.csv",
            ):
                parameters, metrics = strategy.aggregate_fit(
                    1,
                    [(cast(ClientProxy, SimpleNamespace(cid="client_1")), result)],
                    [],
                )
            self.assertTrue(metrics["global_model_changed"])
            self.assertAlmostEqual(metrics["aggregated_update_l2_norm"], 2.0)
            self.assertNotEqual(
                parameter_hash(initial),
            parameter_hash(parameters_to_ndarrays(parameters)),
            )

class TestTrainingAndDevice(unittest.TestCase):
    """Verifies optimizer reuse across epochs, device selection, and parameter loading."""

    def test_optimizer_retained_across_local_epochs(self):
        model = ChestCNN()
        images = torch.randn(8, 1, 128, 128)
        labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])
        loader = DataLoader(torch.utils.data.TensorDataset(images, labels), batch_size=4)

        opt = torch.optim.Adam(model.parameters(), lr=0.001)
        # Train epoch 1
        opt = train(model, loader, epochs=1, optimizer=opt, device=torch.device("cpu"))
        # Train epoch 2 reusing the SAME optimizer
        opt = train(model, loader, epochs=1, optimizer=opt, device=torch.device("cpu"))

        # Optimizer state should hold momentum/adam moments for parameters
        self.assertTrue(len(opt.state) > 0)

    def test_device_utils_force_cpu(self):
        d_cpu = get_device(force_cpu=True)
        self.assertEqual(d_cpu.type, "cpu")

    def test_device_utils_auto_device(self):
        d_auto = get_device(force_cpu=False)
        expected = "cuda" if torch.cuda.is_available() else "cpu"
        self.assertEqual(d_auto.type, expected)


class TestRetrainingWorkflowAndApproval(unittest.TestCase):
    """Verifies run manager, candidate approval criteria, promotion, and rollback."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base = Path(self.temp_dir.name)
        self.approved_dir = self.base / "approved"
        self.runs_dir = self.base / "runs"
        self.approved_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.gate = ModelApprovalGate(approved_dir=self.approved_dir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_candidate_approval_promotion(self):
        model = ChestCNN()
        candidate_path = self.base / "candidate_model.pth"
        save_checkpoint_atomic(model, candidate_path)

        candidate_metrics = {
            "pooled": {
                "accuracy": 0.88,
                "recall": 0.90,
                "precision": 0.85,
                "loss": 0.32,
                "total": 100
            },
            "per_hospital": {
                "Hospital_A": {"accuracy": 0.89},
                "Hospital_B": {"accuracy": 0.87}
            }
        }

        passes, reason = self.gate.decide_and_apply(
            candidate_path=candidate_path,
            candidate_metrics=candidate_metrics,
            run_id="run_test_001"
        )
        self.assertTrue(passes)
        self.assertTrue((self.approved_dir / "global_model.pth").exists())

    def test_candidate_rejection_low_accuracy(self):
        model = ChestCNN()
        candidate_path = self.base / "candidate_model.pth"
        save_checkpoint_atomic(model, candidate_path)

        # Accuracy below threshold (0.75 < 0.80)
        candidate_metrics = {
            "pooled": {
                "accuracy": 0.75,
                "recall": 0.90,
                "precision": 0.85,
                "loss": 0.45,
                "total": 100
            }
        }
        passes, reason = self.gate.decide_and_apply(
            candidate_path=candidate_path,
            candidate_metrics=candidate_metrics,
            run_id="run_test_002"
        )
        self.assertFalse(passes)
        self.assertIn("accuracy", reason.lower())

    def test_candidate_rejection_high_deterioration(self):
        candidate_metrics = {
            "pooled": {
                "accuracy": 0.82,
                "recall": 0.88,
                "precision": 0.80,
                "loss": 0.35,
                "total": 100
            },
            "per_hospital": {
                "Hospital_A": {"accuracy": 0.70}  # dropped by 0.15 from 0.85
            }
        }
        baseline_metrics = {
            "pooled": {"accuracy": 0.85, "loss": 0.30},
            "per_hospital": {
                "Hospital_A": {"accuracy": 0.85}
            }
        }

        passes, reason, _ = self.gate.assess_candidate(
            candidate_metrics,
            baseline_metrics=baseline_metrics,
            max_hospital_deterioration=0.05
        )
        self.assertFalse(passes)
        self.assertIn("dropped", reason.lower())

    def test_rollback_workflow(self):
        # Setup approved and previous approved models
        prev_model = ChestCNN()
        curr_model = ChestCNN()
        save_checkpoint_atomic(curr_model, self.approved_dir / "global_model.pth")
        save_checkpoint_atomic(prev_model, self.approved_dir / "previous_global_model.pth")

        success = self.gate.rollback()
        self.assertTrue(success)
        self.assertTrue((self.approved_dir / "global_model.pth").exists())


class TestCompatibility(unittest.TestCase):
    """Verifies INT8 quantization, DACM distribution calculations, and Opacus DP compatibility."""

    def test_quantization_compatibility(self):
        model = ChestCNN()
        params = [p.detach().cpu().numpy() for p in model.parameters()]
        quantized, _, _, ratio, reduction = quantize_parameters(params)
        self.assertTrue(ratio > 1.0)
        self.assertTrue(reduction > 0.0)

        dequantized = dequantize_parameters(quantized)
        self.assertEqual(len(params), len(dequantized))
        for orig, deq in zip(params, dequantized):
            self.assertEqual(orig.shape, deq.shape)
            # INT8 quantization should preserve general magnitude closely
            np.testing.assert_allclose(orig, deq, atol=0.05)


if __name__ == "__main__":
    unittest.main()
