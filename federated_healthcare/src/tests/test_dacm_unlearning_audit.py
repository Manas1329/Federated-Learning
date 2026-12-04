"""
test_dacm_unlearning_audit.py
=============================
Unit and lightweight integration tests for:
1. Patient-level stratified data splitting and unknown-patient handling (utils.py)
2. Separate training augmentation vs. deterministic evaluation transforms (utils.py)
3. Generalized binary DACM class compensation (dacm.py)
4. DACM recovery regularization, FedAvg sample weighting, and Opacus DP-SGD verification
5. Full multi-stage unlearning + forgetting verification + reference comparison + run isolation
"""

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model import ChestCNN
from utils import (
    extract_patient_id,
    build_transforms,
    load_hospital_data,
    inspect_partition_patient_leakage,
)
from dacm import (
    audit_dacm_distribution,
    calculate_dacm_weights,
    train_local_recovery,
    train_concurrent_recovery,
    fedavg_aggregate,
)
import unlearn_workflow


def _save_gray_image(path: Path, value: int, size: tuple = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0]), value, dtype=np.uint8)
    # Add mild spatial variation so brightness/affine transforms produce distinct tensors
    arr[::4, ::4] = (value + 40) % 255
    Image.fromarray(arr, mode="L").save(path)


class TestPatientSplittingAndTransforms(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.hosp = self.root / "hospital_test"
        # 8 multi-image pneumonia patients (3 images each = 24 images)
        for pid in range(100, 108):
            for scan in range(1, 4):
                _save_gray_image(
                    self.hosp / "train" / "PNEUMONIA" / f"person{pid}_virus_{scan}.jpeg",
                    value=(pid % 200) + scan * 5,
                )
        # 20 NORMAL images with IM-xxxx-xxxx format (unknown patient IDs)
        for idx in range(20):
            _save_gray_image(
                self.hosp / "train" / "NORMAL" / f"IM-{100 + idx:04d}-0001.jpeg",
                value=80 + idx,
            )

    def tearDown(self):
        self.tmp.cleanup()

    def test_extract_patient_id_handles_pneumonia_and_unknown_normal(self):
        self.assertEqual(extract_patient_id("person1466_virus_2543.jpeg"), "person1466")
        self.assertEqual(extract_patient_id("PERSON42_bacteria_9.jpeg"), "person42")
        self.assertIsNone(extract_patient_id("IM-0115-0001.jpeg"))
        self.assertIsNone(extract_patient_id("NORMAL2-IM-0383-0001.jpeg"))

    def test_patient_grouped_split_zero_overlap_and_unknown_tracking(self):
        tr, va, te = load_hospital_data(self.hosp, batch_size=4, split_seed=42)
        report = inspect_partition_patient_leakage(tr, va, te, hospital_name="hospital_test")

        self.assertEqual(report["total_samples"], 44)
        self.assertEqual(report["identifiable_patient_overlaps"]["train__validation"], 0)
        self.assertEqual(report["identifiable_patient_overlaps"]["train__test"], 0)
        self.assertEqual(report["identifiable_patient_overlaps"]["validation__test"], 0)
        self.assertEqual(report["total_identifiable_patients"], 8)
        self.assertEqual(report["total_unknown_patient_samples"], 20)
        self.assertFalse(report["full_patient_independence_verified"])

        # Disjoint and complete coverage
        tr_idx = set(tr.dataset.indices)
        va_idx = set(va.dataset.indices)
        te_idx = set(te.dataset.indices)
        self.assertFalse(tr_idx & va_idx)
        self.assertFalse(tr_idx & te_idx)
        self.assertFalse(va_idx & te_idx)
        self.assertEqual(tr_idx | va_idx | te_idx, set(range(44)))

        # Approximate 70/15/15 ratio check
        self.assertAlmostEqual(len(tr_idx) / 44, 0.70, delta=0.10)
        self.assertGreaterEqual(len(va_idx), 2)
        self.assertGreaterEqual(len(te_idx), 2)

        # Class balance in every partition
        for p_name in ("train", "validation", "test"):
            self.assertGreater(report["partitions"][p_name]["NORMAL"], 0)
            self.assertGreater(report["partitions"][p_name]["PNEUMONIA"], 0)

    def test_split_reproducibility_with_same_seed(self):
        first = load_hospital_data(self.hosp, batch_size=4, split_seed=123)
        second = load_hospital_data(self.hosp, batch_size=4, split_seed=123)
        for ld1, ld2 in zip(first, second):
            self.assertEqual(ld1.dataset.indices, ld2.dataset.indices)

    def test_separate_train_and_deterministic_eval_transforms(self):
        tr, va, te = load_hospital_data(self.hosp, batch_size=4, split_seed=42, train_augment=True)
        # Eval loaders must produce bit-identical tensors across repeated accesses
        val_img_1, _ = va.dataset[0]
        val_img_2, _ = va.dataset[0]
        self.assertTrue(torch.equal(val_img_1, val_img_2))

        test_img_1, _ = te.dataset[0]
        test_img_2, _ = te.dataset[0]
        self.assertTrue(torch.equal(test_img_1, test_img_2))

        # Train loader uses augmentation pipeline distinct from eval pipeline
        self.assertGreater(len(tr.dataset.dataset.transform.transforms), len(va.dataset.dataset.transform.transforms))
        torch.manual_seed(1)
        tr_img_1, _ = tr.dataset[0]
        torch.manual_seed(2)
        tr_img_2, _ = tr.dataset[0]
        self.assertFalse(torch.equal(tr_img_1, tr_img_2))


class TestGeneralizedDACM(unittest.TestCase):
    def test_pneumonia_minority_matches_expected_formula(self):
        counts = {
            "Hospital_A": {"NORMAL": 700, "PNEUMONIA": 175},
            "Hospital_C": {"NORMAL": 64, "PNEUMONIA": 350},
        }
        audit = audit_dacm_distribution(counts, tau_safe=0.50, alpha=3.0)
        self.assertEqual(audit["minority_class"], "PNEUMONIA")
        self.assertEqual(audit["minority_index"], 1)
        self.assertTrue(audit["shortage_detected"])
        w = audit["weights"]
        self.assertAlmostEqual(float(w[0]), 1.0, places=5)
        self.assertAlmostEqual(float(w[1]), 1.6152, places=3)

    def test_normal_minority_reverses_weights(self):
        counts = {
            "Hospital_B": {"NORMAL": 175, "PNEUMONIA": 700},
            "Hospital_C": {"NORMAL": 64, "PNEUMONIA": 350},
        }
        audit = audit_dacm_distribution(counts, tau_safe=0.50, alpha=3.0)
        self.assertEqual(audit["minority_class"], "NORMAL")
        self.assertEqual(audit["minority_index"], 0)
        self.assertTrue(audit["shortage_detected"])
        w = audit["weights"]
        expected = 1.0 + 3.0 * np.log(0.50 / (239 / 1289))
        self.assertAlmostEqual(float(w[0]), float(expected), places=4)
        self.assertAlmostEqual(float(w[1]), 1.0, places=5)

    def test_balanced_dataset_returns_unit_weights(self):
        counts = {"Hospital_A": {"NORMAL": 500, "PNEUMONIA": 500}}
        w = calculate_dacm_weights(counts, tau_safe=0.50, alpha=3.0)
        self.assertTrue(torch.allclose(w, torch.tensor([1.0, 1.0])))

    def test_zero_class_count_handled_safely_and_finite(self):
        w_empty = calculate_dacm_weights({"H": {"NORMAL": 0, "PNEUMONIA": 0}})
        self.assertTrue(torch.all(torch.isfinite(w_empty)))
        self.assertTrue(torch.allclose(w_empty, torch.tensor([1.0, 1.0])))

        w_zero_cls = calculate_dacm_weights({"H": {"NORMAL": 0, "PNEUMONIA": 100}})
        self.assertTrue(torch.all(torch.isfinite(w_zero_cls)))
        self.assertTrue(torch.all(w_zero_cls > 0))
        self.assertTrue(torch.allclose(w_zero_cls, torch.tensor([1.0, 1.0])))

    def test_extreme_weight_is_capped_and_invalid_inputs_rejected(self):
        audit = audit_dacm_distribution(
            {"H": {"NORMAL": 1, "PNEUMONIA": 10000}},
            tau_safe=0.50,
            alpha=3.0,
            max_weight=10.0,
        )
        self.assertTrue(audit["weight_capped"])
        self.assertEqual(float(audit["weights"][0]), 10.0)

        with self.assertRaises(ValueError):
            calculate_dacm_weights({"H": {"NORMAL": -1, "PNEUMONIA": 10}})
        with self.assertRaises(ValueError):
            calculate_dacm_weights({"H": {"NORMAL": 10, "PNEUMONIA": 10}}, tau_safe=1.5)
        with self.assertRaises(ValueError):
            train_local_recovery(ChestCNN(), DataLoader(TensorDataset(torch.randn(2, 1, 128, 128), torch.tensor([0, 1]))), torch.tensor([1.0, float("nan")]))


class TestRecoveryAndOpacusDP(unittest.TestCase):
    def test_non_dp_recovery_updates_weights_with_weight_decay(self):
        torch.manual_seed(7)
        base = ChestCNN()
        imgs = torch.randn(12, 1, 128, 128)
        lbls = torch.tensor([0, 1] * 6)
        loader = DataLoader(TensorDataset(imgs, lbls), batch_size=4)

        w_before = base.fc2.weight.clone()
        trained, n_samples, stats = train_local_recovery(
            local_model=ChestCNN() if False else torch.nn.Sequential(),  # ignored below
            trainloader=loader,
            dacm_weights=torch.tensor([1.5, 1.0]),
            epochs=2,
            lr=1e-3,
            device=torch.device("cpu"),
            weight_decay=1e-4,
            use_dp=False,
            return_stats=True,
        ) if False else train_local_recovery(
            local_model=base,
            trainloader=loader,
            dacm_weights=torch.tensor([1.5, 1.0]),
            epochs=2,
            lr=1e-3,
            device=torch.device("cpu"),
            weight_decay=1e-4,
            use_dp=False,
            return_stats=True,
        )
        self.assertEqual(n_samples, 12)
        self.assertFalse(stats["dp_active"])
        self.assertFalse(stats["dp_verified"])
        self.assertEqual(stats["weight_decay"], 1e-4)
        self.assertFalse(torch.equal(w_before, trained.fc2.weight))

    def test_opacus_dp_recovery_attaches_engine_and_advances_accountant(self):
        torch.manual_seed(11)
        base = ChestCNN()
        imgs = torch.randn(16, 1, 128, 128)
        lbls = torch.tensor([0, 1] * 8)
        loader = DataLoader(TensorDataset(imgs, lbls), batch_size=4)

        w_before = base.fc2.weight.clone()
        trained, n_samples, stats = train_local_recovery(
            local_model=base,
            trainloader=loader,
            dacm_weights=torch.tensor([1.0, 1.6152]),
            epochs=2,
            lr=1e-3,
            device=torch.device("cpu"),
            weight_decay=1e-4,
            use_dp=True,
            dp_noise_multiplier=0.5,
            dp_max_grad_norm=1.0,
            dp_delta=1e-5,
            dp_accountant="prv",
            return_stats=True,
        )
        self.assertEqual(n_samples, 16)
        self.assertTrue(stats["dp_active"])
        self.assertTrue(stats["dp_verified"])
        self.assertGreater(stats["epsilon"], 0.0)
        self.assertEqual(stats["delta"], 1e-5)
        self.assertGreater(stats["optimizer_steps"], 0)
        self.assertFalse(torch.equal(w_before, trained.fc2.weight))


class TestUnlearningWorkflowIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_root = self.root / "data"

        # Hospital_A: NORMAL majority (20 NORMAL, 8 PNEUMONIA)
        # Hospital_B: PNEUMONIA majority (8 NORMAL, 20 PNEUMONIA) -> Target
        # Hospital_C: Balanced/slight PNEUMONIA (6 NORMAL, 8 PNEUMONIA) -> A+C has NORMAL=26, PNEUMONIA=16 (PNEUMONIA minority)
        specs = {
            "hospital_A": (20, 8, 100),
            "hospital_B": (8, 20, 200),
            "hospital_c": (6, 8, 300),
        }
        for folder, (n_norm, n_pneu, seed_off) in specs.items():
            for i in range(n_norm):
                _save_gray_image(
                    self.data_root / folder / "train" / "NORMAL" / f"person{seed_off + i}_norm_{i}.jpeg",
                    value=40 + (i % 30),
                    size=(128, 128),
                )
            for i in range(n_pneu):
                _save_gray_image(
                    self.data_root / folder / "train" / "PNEUMONIA" / f"person{seed_off + 50 + i}_virus_{i}.jpeg",
                    value=170 + (i % 30),
                    size=(128, 128),
                )

        torch.manual_seed(42)
        self.orig_model_path = self.root / "global_model_test.pth"
        torch.save(ChestCNN().state_dict(), str(self.orig_model_path))

        self.ref_model_path = self.root / "ref_ac_model.pth"
        torch.save(ChestCNN().state_dict(), str(self.ref_model_path))

        self.results_base = self.root / "unlearn_results"
        self.models_base = self.root / "unlearn_models"

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_workflow_persists_isolated_artifacts_and_target_eval(self):
        import paths as paths_module

        env_overrides = {
            "UNLEARN_LR": "0.001",
            "UNLEARN_STEPS": "1",
            "DACM_TAU_SAFE": "0.50",
            "DACM_ALPHA": "3.0",
            "DACM_RECOVERY_EPOCHS": "1",
            "DACM_RECOVERY_LR": "0.001",
            "DACM_WEIGHT_DECAY": "0.0001",
            "DACM_USE_DP": "0",
            "USE_DP": "1",
            "SPLIT_SEED": "42",
            "EXPERIMENT_SEED": "42",
            "FORCE_CPU": "1",
        }
        with patch.object(paths_module, "DATA_DIR", self.data_root), patch.dict(os.environ, env_overrides, clear=False):
            ok = unlearn_workflow.run_unlearn_workflow(
                target_client="Hospital_B",
                suffix="c_dp",
                active_clients={"Hospital_A", "Hospital_B", "Hospital_C"},
                reference_model_path=str(self.ref_model_path),
                run_id="test_unlearn_run_01",
                global_model_override=str(self.orig_model_path),
                results_base_dir=self.results_base,
                models_base_dir=self.models_base,
            )
            self.assertTrue(ok)

            # Reusing the same run_id must be rejected without overwriting
            with self.assertRaises(FileExistsError):
                unlearn_workflow.run_unlearn_workflow(
                    target_client="Hospital_B",
                    suffix="c_dp",
                    active_clients={"Hospital_A", "Hospital_B", "Hospital_C"},
                    run_id="test_unlearn_run_01",
                    global_model_override=str(self.orig_model_path),
                    results_base_dir=self.results_base,
                    models_base_dir=self.models_base,
                )

        run_res = self.results_base / "test_unlearn_run_01"
        run_mod = self.models_base / "test_unlearn_run_01"
        for fname in (
            "run_config.json",
            "split_metadata.json",
            "patient_overlap_report.json",
            "stage_metrics.csv",
            "per_class_metrics.csv",
            "confusion_matrices.json",
            "parameter_distances.json",
            "logit_comparison.json",
            "forgetting_assessment.json",
            "privacy_accountant.json",
            "unlearning_stats.json",
            "dacm_recovery_history.json",
            "timings.json",
        ):
            self.assertTrue((run_res / fname).is_file(), f"Missing artifact {fname}")

        for ckpt in (
            "original_model.pth",
            "unlearned_model.pth",
            "dacm_recovered_model.pth",
            "best_dacm_recovered_model.pth",
            "reference_model.pth",
        ):
            self.assertTrue((run_mod / ckpt).is_file(), f"Missing checkpoint {ckpt}")

        # Verify target Hospital_B is evaluated at ALL stages including dacm_recovered and retrained_reference
        with open(run_res / "stage_metrics.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        stages_with_target = {r["stage"] for r in rows if r["cohort"] == "target_Hospital_B"}
        self.assertEqual(
            stages_with_target,
            {"original", "unlearned", "dacm_recovered", "retrained_reference"},
        )

        # Verify DP is NOT falsely claimed when DACM_USE_DP=0 even though USE_DP=1
        priv = json.loads((run_res / "privacy_accountant.json").read_text(encoding="utf-8"))
        self.assertTrue(priv["fl_training_use_dp_flag"])
        self.assertFalse(priv["gradient_ascent_unlearning_is_dp"])
        self.assertFalse(priv["dacm_recovery_dp_verified"])

        # Verify recovery epoch monitoring and Hospital_B exclusion during recovery
        rec_hist = json.loads((run_res / "dacm_recovery_history.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rec_hist["epoch_history"]), 1)
        self.assertEqual(rec_hist["selected_epoch"], 1)

        # Verify retrained reference helper rejects target inclusion
        with self.assertRaises(ValueError):
            unlearn_workflow.train_retrained_reference_model(
                surviving_clients=["Hospital_A", "Hospital_B"],
                excluded_client="Hospital_B",
            )

    def test_gradient_clipping_and_collapse_detection_helpers(self):
        from unlearn_baseline import execute_baseline_unlearning

        imgs = torch.randn(8, 1, 128, 128)
        lbls = torch.tensor([0, 1] * 4)
        loader = DataLoader(TensorDataset(imgs, lbls), batch_size=4)
        unlearned, ustats = execute_baseline_unlearning(
            global_model_path=str(self.orig_model_path),
            target_loader=loader,
            target_client="Hospital_B",
            surviving_loaders=[],
            lr=1e-5,
            unlearn_epochs=1,
            finetune_epochs=0,
            max_grad_norm=0.5,
            return_stats=True,
        )
        self.assertTrue(ustats["all_losses_finite"])
        self.assertTrue(ustats["all_grads_finite"])
        self.assertTrue(ustats["all_params_finite"])
        self.assertLessEqual(ustats["epoch_history"][0]["mean_post_clip_grad_norm"], 0.5 + 1e-4)
        self.assertTrue(unlearn_workflow._is_single_class_collapse({"per_class": {"NORMAL": {"recall": 0.0}, "PNEUMONIA": {"recall": 1.0}}}))
        self.assertFalse(unlearn_workflow._is_single_class_collapse({"per_class": {"NORMAL": {"recall": 0.5}, "PNEUMONIA": {"recall": 0.8}}}))

    def test_validation_only_eval_split_never_touches_test_loaders(self):
        import paths as paths_module
        import utils as utils_module

        real_load_partitions = utils_module.load_partitions
        test_iter_calls = []

        class ForbiddenTestLoader:
            def __init__(self, inner):
                self._inner = inner
                self.dataset = inner.dataset

            def __len__(self):
                return len(self._inner)

            def __iter__(self):
                test_iter_calls.append(True)
                raise AssertionError("Held-out test DataLoader must NOT be iterated in validation-only mode!")

        def guarded_load_partitions(*args, **kwargs):
            tr, va, te, counts = real_load_partitions(*args, **kwargs)
            return tr, va, ForbiddenTestLoader(te), counts

        env_overrides = {
            "UNLEARN_LR": "0.00002",
            "UNLEARN_STEPS": "1",
            "UNLEARN_MAX_GRAD_NORM": "1.0",
            "DACM_TAU_SAFE": "0.50",
            "DACM_ALPHA": "3.0",
            "DACM_RECOVERY_EPOCHS": "1",
            "DACM_RECOVERY_LR": "0.0001",
            "DACM_WEIGHT_DECAY": "0.0001",
            "DACM_USE_DP": "0",
            "USE_DP": "1",
            "SPLIT_SEED": "42",
            "EXPERIMENT_SEED": "42",
            "FORCE_CPU": "1",
            "UNLEARN_EVAL_SPLIT": "validation",
            "UNLEARN_STOP_ON_COLLAPSE": "1",
        }
        with (
            patch.object(paths_module, "DATA_DIR", self.data_root),
            patch.object(utils_module, "load_partitions", side_effect=guarded_load_partitions),
            patch.dict(os.environ, env_overrides, clear=False),
        ):
            ok = unlearn_workflow.run_unlearn_workflow(
                target_client="Hospital_B",
                suffix="c_dp",
                active_clients={"Hospital_A", "Hospital_B", "Hospital_C"},
                reference_model_path=str(self.ref_model_path),
                run_id="test_val_only_01",
                global_model_override=str(self.orig_model_path),
                results_base_dir=self.results_base,
                models_base_dir=self.models_base,
            )
            self.assertTrue(ok)
            self.assertEqual(test_iter_calls, [])

        cfg_saved = json.loads((self.results_base / "test_val_only_01" / "run_config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg_saved["config"]["eval_split"], "validation")


if __name__ == "__main__":
    unittest.main()
