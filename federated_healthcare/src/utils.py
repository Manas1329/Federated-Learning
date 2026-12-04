"""
utils.py
========
Data loading and partition utilities for Federated Healthcare Learning.
Loads the split_data.py hospital folders and creates reproducible,
patient-grouped stratified train/validation/test subsets in memory with
separate training augmentation and deterministic evaluation transforms.
"""

import os
import re
import sys
from pathlib import Path
from typing import Tuple, Any, Union, Optional, Dict, List
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision import transforms

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from paths import resolve_data_path

_PATIENT_ID_PATTERN = re.compile(r"^(person\d+)(?:_|$)", re.IGNORECASE)


def extract_patient_id(filename_or_path: Union[str, Path]) -> Optional[str]:
    """
    Extract a reliable patient identifier from a chest X-ray filename.

    Supports pneumonia filenames formatted as ``personXXXX_<type>_<id>.<ext>``
    (and synthetic test filenames formatted as ``personXXXX_...``).

    Returns:
        Canonical lowercase patient ID (e.g. ``'person1000'``), or ``None``
        when no reliable patient identifier exists (e.g. ``IM-xxxx-xxxx`` or
        ``NORMAL2-IM-xxxx-xxxx``). Unknown identities must NOT be assumed to
        represent independent patients.
    """
    stem = Path(filename_or_path).stem
    match = _PATIENT_ID_PATTERN.match(stem)
    if match:
        return match.group(1).lower()
    return None


def build_transforms(img_size: int = 128, augment: bool = False) -> transforms.Compose:
    """
    Build separate deterministic evaluation or medically conservative training transforms.

    Medical and experimental justification for training augmentations:
        - ``RandomAffine(degrees=7, translate=(0.05, 0.05))`` simulates minor
          patient rotation and framing offsets encountered during portable or
          upright chest radiography without cropping lung apices or
          costophrenic angles.
        - ``ColorJitter(brightness=0.10, contrast=0.10)`` accounts for modest
          exposure/tube-voltage differences across scanners while preserving
          relative opacity gradients.
        - Horizontal/vertical flips are intentionally excluded because chest
          radiographs carry strict left-right anatomical laterality (cardiac
          silhouette, aortic arch, hemidiaphragm asymmetry) and flipping can
          create anatomically invalid or pathologically misleading samples.

    Validation and test transforms apply zero random augmentation.
    """
    if augment:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((img_size, img_size)),
            transforms.RandomAffine(degrees=7, translate=(0.05, 0.05)),
            transforms.ColorJitter(brightness=0.10, contrast=0.10),
            transforms.ToTensor(),
        ])
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])


def _compute_target_counts(total_items: int, ratios: np.ndarray) -> np.ndarray:
    """Compute non-empty integer partition targets summing to total_items."""
    counts = np.floor(total_items * ratios).astype(int)
    remainder = total_items - int(counts.sum())
    fractional = total_items * ratios - counts
    for index in np.argsort(-fractional)[:remainder]:
        counts[index] += 1

    for empty_index in np.flatnonzero(counts == 0):
        donor_index = int(np.argmax(counts))
        if counts[donor_index] <= 1:
            raise ValueError(
                f"Cannot populate all three partitions from {total_items} sample(s)/group(s)."
            )
        counts[donor_index] -= 1
        counts[empty_index] += 1
    return counts


def _patient_grouped_stratified_split(
    samples: List[Tuple[str, int]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    split_seed: int,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Stratified 3-way split preserving patient-level grouping where identifiable.

    - Samples with an identifiable ``personXXXX`` ID are grouped atomically so
      every image of a patient lands in the exact same partition.
    - Samples without a reliable patient ID (``extract_patient_id(...) is None``)
      are explicitly tracked as unknown-identity units and split reproducibly;
      they are never counted as verified independent patients.
    """
    ratios = np.asarray([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    if not np.all(np.isfinite(ratios)) or np.any(ratios <= 0):
        raise ValueError("Train, validation, and test ratios must be finite and positive.")
    ratios /= ratios.sum()

    rng = np.random.RandomState(split_seed)
    split_names = ("train", "validation", "test")
    split_buckets: List[List[int]] = [[], [], []]

    targets = np.asarray([label for _, label in samples], dtype=int)
    for class_id in sorted(set(targets.tolist())):
        class_indices = np.flatnonzero(targets == class_id).tolist()
        if len(class_indices) < 3:
            raise ValueError(
                f"Class {class_id} has {len(class_indices)} image(s); at least "
                "three are required to populate train, validation, and test."
            )

        groups_map: Dict[Tuple[str, Any], List[int]] = {}
        for idx in class_indices:
            pid = extract_patient_id(samples[idx][0])
            group_key = ("patient", pid) if pid is not None else ("unknown", idx)
            groups_map.setdefault(group_key, []).append(idx)

        if len(groups_map) < 3:
            raise ValueError(
                f"Class {class_id} has only {len(groups_map)} patient/identity group(s); "
                "at least 3 independent groups are required to split without patient leakage."
            )

        # Deterministic shuffle of groups within this class
        group_items = list(groups_map.items())
        order = rng.permutation(len(group_items))
        shuffled_groups = [group_items[i][1] for i in order]

        target_counts = _compute_target_counts(len(class_indices), ratios)
        current_counts = np.zeros(3, dtype=int)
        class_splits: List[List[int]] = [[], [], []]

        # First guarantee every split gets at least 1 group (smallest groups to val/test first)
        if len(shuffled_groups) == 3:
            # Sort ascending by size and assign smallest to test/val, largest to train
            sized = sorted(shuffled_groups, key=len)
            class_splits[2].extend(sized[0])
            class_splits[1].extend(sized[1])
            class_splits[0].extend(sized[2])
        else:
            # Greedy balanced assignment by normalized remaining capacity
            # Assign larger groups first (with deterministic tie-break from shuffled order)
            # after seeding 1 group per split if needed.
            indexed_groups = list(enumerate(shuffled_groups))
            # Process in shuffled order to preserve seed randomness while steering toward target ratios
            remaining_groups = len(indexed_groups)
            for pos, (_, grp_indices) in enumerate(indexed_groups):
                empty_splits = [s for s in range(3) if len(class_splits[s]) == 0]
                groups_left_after = remaining_groups - pos - 1
                if empty_splits and groups_left_after < len(empty_splits):
                    chosen = empty_splits[0]
                elif empty_splits and len(grp_indices) <= max(1, int(target_counts[empty_splits[-1]])):
                    # Prefer filling splits in proportion deficit order, ensuring no split stays empty
                    scores = [
                        (target_counts[s] - current_counts[s]) / max(float(target_counts[s]), 1.0)
                        for s in range(3)
                    ]
                    chosen = int(np.argmax(scores))
                    if len(class_splits[chosen]) > 0 and groups_left_after <= len(empty_splits):
                        chosen = empty_splits[0]
                else:
                    scores = [
                        (target_counts[s] - current_counts[s]) / max(float(target_counts[s]), 1.0)
                        for s in range(3)
                    ]
                    chosen = int(np.argmax(scores))

                class_splits[chosen].extend(grp_indices)
                current_counts[chosen] += len(grp_indices)

        for s_idx, s_name in enumerate(split_names):
            if not class_splits[s_idx]:
                raise RuntimeError(
                    f"Split '{s_name}' ended up empty for class {class_id} after patient grouping."
                )
            split_buckets[s_idx].extend(sorted(class_splits[s_idx]))

    return split_buckets[0], split_buckets[1], split_buckets[2]


def _stratified_split_indices(
    targets: List[int],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    split_seed: int,
    samples: Optional[List[Tuple[str, int]]] = None,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Backward-compatible entry point for stratified splitting.
    When ``samples`` (with filenames) is provided, delegates to patient-grouped splitting.
    """
    if samples is not None:
        return _patient_grouped_stratified_split(
            samples=samples,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            split_seed=split_seed,
        )
    synthetic_samples = [(f"unknown_{i}.jpeg", int(t)) for i, t in enumerate(targets)]
    return _patient_grouped_stratified_split(
        samples=synthetic_samples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_seed=split_seed,
    )


def inspect_partition_patient_leakage(
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    test_loader: DataLoader,
    hospital_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Read-only audit of sample counts, class distribution, identifiable patients,
    unknown-patient sample counts, and pairwise patient overlap across partitions.
    """
    loaders: Dict[str, DataLoader] = {"train": train_loader}
    if val_loader is not None:
        loaders["validation"] = val_loader
    loaders["test"] = test_loader

    total_samples = sum(len(ld.dataset) for ld in loaders.values())
    partition_stats: Dict[str, Dict[str, Any]] = {}
    patient_sets: Dict[str, set[str]] = {}
    index_sets: Dict[str, set[int]] = {}

    for split_name, loader in loaders.items():
        subset = loader.dataset
        base = subset.dataset
        indices = list(subset.indices)
        index_sets[split_name] = set(indices)

        normal_count = 0
        pneumonia_count = 0
        pids: set[str] = set()
        unknown_count = 0

        for idx in indices:
            img_path, label = base.samples[idx]
            if int(label) == 0:
                normal_count += 1
            elif int(label) == 1:
                pneumonia_count += 1
            pid = extract_patient_id(img_path)
            if pid is not None:
                pids.add(pid)
            else:
                unknown_count += 1

        patient_sets[split_name] = pids
        partition_stats[split_name] = {
            "samples": len(indices),
            "ratio": (len(indices) / total_samples) if total_samples else 0.0,
            "NORMAL": normal_count,
            "PNEUMONIA": pneumonia_count,
            "identifiable_patients": len(pids),
            "unknown_patient_samples": unknown_count,
        }

    overlaps: Dict[str, List[str]] = {}
    split_keys = list(loaders.keys())
    for i in range(len(split_keys)):
        for j in range(i + 1, len(split_keys)):
            a, b = split_keys[i], split_keys[j]
            shared_patients = sorted(patient_sets[a] & patient_sets[b])
            overlaps[f"{a}__{b}"] = shared_patients
            shared_indices = index_sets[a] & index_sets[b]
            if shared_indices:
                raise RuntimeError(
                    f"Image index overlap detected between {a} and {b} for {hospital_name}: "
                    f"{len(shared_indices)} sample(s)."
                )
            if shared_patients:
                raise AssertionError(
                    f"Identifiable patient overlap detected between {a} and {b} for "
                    f"{hospital_name}: {len(shared_patients)} patient(s) ({shared_patients[:5]})."
                )

    total_unknown = sum(s["unknown_patient_samples"] for s in partition_stats.values())
    all_identifiable = set().union(*patient_sets.values()) if patient_sets else set()

    return {
        "hospital": hospital_name,
        "total_samples": total_samples,
        "total_identifiable_patients": len(all_identifiable),
        "total_unknown_patient_samples": total_unknown,
        "full_patient_independence_verified": (total_unknown == 0),
        "partitions": partition_stats,
        "identifiable_patient_overlaps": {k: len(v) for k, v in overlaps.items()},
    }


def load_hospital_data(
    data_path: Union[str, Path],
    batch_size: int = 32,
    img_size: int = 128,
    return_val: bool = True,
    split_seed: Optional[int] = None,
    train_ratio: Optional[float] = None,
    val_ratio: Optional[float] = None,
    test_ratio: Optional[float] = None,
    train_augment: bool = True,
) -> Any:
    """
    Load chest X-ray images from the split_data.py hospital folder:
        data_path/
            train/
                NORMAL/
                PNEUMONIA/

    Train, validation, and test subsets are stratified in memory using
    patient-level grouping for identifiable ``personXXXX`` filenames, and use
    separate training augmentation vs. deterministic evaluation transforms.

    Returns:
        If return_val is True (default):
            (trainloader, validationloader, testloader)
        If return_val is False:
            (trainloader, testloader)
    """
    if split_seed is None:
        split_seed = int(os.environ.get("SPLIT_SEED", "42"))
    if train_ratio is None:
        train_ratio = float(os.environ.get("TRAIN_RATIO", "0.70"))
    if val_ratio is None:
        val_ratio = float(os.environ.get("VALIDATION_RATIO", "0.15"))
    if test_ratio is None:
        test_ratio = float(os.environ.get("TEST_RATIO", "0.15"))

    data_path = Path(data_path)
    train_path = data_path / "train"
    if not train_path.is_dir():
        raise FileNotFoundError(
            f"Hospital training folder not found: {train_path}. "
            "Expected data/<hospital>/train/NORMAL and PNEUMONIA."
        )
    expected_classes = {"NORMAL", "PNEUMONIA"}
    missing_classes = sorted(
        class_name for class_name in expected_classes
        if not (train_path / class_name).is_dir()
    )
    if missing_classes:
        raise FileNotFoundError(
            f"Missing class directory/directories for {data_path}: "
            f"{', '.join(missing_classes)}"
        )

    train_transform = build_transforms(img_size=img_size, augment=train_augment)
    eval_transform = build_transforms(img_size=img_size, augment=False)

    # Separate ImageFolder instances ensure val/test NEVER invoke random augmentation
    # while sharing identical deterministic sample ordering and targets.
    base_train_dataset = ImageFolder(str(train_path), transform=train_transform)
    base_eval_dataset = ImageFolder(str(train_path), transform=eval_transform)

    expected_mapping = {"NORMAL": 0, "PNEUMONIA": 1}
    if base_eval_dataset.class_to_idx != expected_mapping:
        raise ValueError(
            f"Unexpected class mapping for {data_path}: {base_eval_dataset.class_to_idx}; "
            f"expected {expected_mapping}."
        )
    if not base_eval_dataset.samples:
        raise ValueError(f"No supported images found in hospital training folder: {train_path}")
    if base_train_dataset.samples != base_eval_dataset.samples:
        raise RuntimeError(f"Train and eval dataset sample ordering diverged for {data_path}.")

    train_indices, val_indices, test_indices = _patient_grouped_stratified_split(
        samples=base_eval_dataset.samples,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_seed=split_seed,
    )
    partitions = (train_indices, val_indices, test_indices)
    partition_sets = [set(indices) for indices in partitions]
    if any(not indices for indices in partitions):
        raise ValueError(f"At least one data partition is empty for hospital {data_path}.")
    if (
        partition_sets[0] & partition_sets[1]
        or partition_sets[0] & partition_sets[2]
        or partition_sets[1] & partition_sets[2]
    ):
        raise RuntimeError(f"Data partitions overlap for hospital {data_path}.")
    if set.union(*partition_sets) != set(range(len(base_eval_dataset))):
        raise RuntimeError(f"Data partitions do not cover every image for {data_path}.")
    if sum(map(len, partitions)) != len(base_eval_dataset):
        raise RuntimeError(f"Partition totals do not match the dataset size for {data_path}.")

    train_dataset = Subset(base_train_dataset, train_indices)
    val_dataset = Subset(base_eval_dataset, val_indices)
    test_dataset = Subset(base_eval_dataset, test_indices)

    generator = torch.Generator()
    generator.manual_seed(split_seed)
    trainloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    valloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    testloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    leakage_report = inspect_partition_patient_leakage(
        trainloader,
        valloader,
        testloader,
        hospital_name=data_path.name,
    )

    class_names = ("NORMAL", "PNEUMONIA")
    targets = np.asarray(base_eval_dataset.targets)
    total_counts = {
        class_name: int(np.count_nonzero(targets == base_eval_dataset.class_to_idx[class_name]))
        for class_name in class_names
    }
    print(
        f"[DataSplit] {data_path} | Total: NORMAL={total_counts['NORMAL']}, "
        f"PNEUMONIA={total_counts['PNEUMONIA']}, samples={len(base_eval_dataset)}, "
        f"identifiable_patients={leakage_report['total_identifiable_patients']}, "
        f"unknown_patient_samples={leakage_report['total_unknown_patient_samples']}"
    )
    for partition_name in ("train", "validation", "test"):
        p_stat = leakage_report["partitions"][partition_name]
        print(
            f"[DataSplit] {data_path.name} {partition_name}: "
            f"NORMAL={p_stat['NORMAL']}, PNEUMONIA={p_stat['PNEUMONIA']}, "
            f"samples={p_stat['samples']}, ratio={p_stat['ratio']:.4f}, "
            f"unique_patients={p_stat['identifiable_patients']}, "
            f"unknown_patient_samples={p_stat['unknown_patient_samples']}"
        )
    print(
        f"[DataSplit] {data_path.name} identifiable patient overlaps: "
        f"train^val={leakage_report['identifiable_patient_overlaps']['train__validation']}, "
        f"train^test={leakage_report['identifiable_patient_overlaps']['train__test']}, "
        f"val^test={leakage_report['identifiable_patient_overlaps']['validation__test']} "
        f"(train_augment={train_augment})"
    )
    if leakage_report["total_unknown_patient_samples"] > 0:
        print(
            f"[DataSplit] Note: {leakage_report['total_unknown_patient_samples']} sample(s) in "
            f"{data_path.name} lack reliable patient IDs (e.g. IM-xxxx-xxxx) and were marked "
            "unknown; full patient-independent evaluation cannot be guaranteed for those samples."
        )

    if return_val:
        return trainloader, valloader, testloader
    else:
        return trainloader, testloader


def load_partitions(
    client_id: str = "Hospital_A",
    batch_size: int = 32,
    return_val: bool = False,
    train_augment: bool = True,
    split_seed: Optional[int] = None,
    train_ratio: Optional[float] = None,
    val_ratio: Optional[float] = None,
    test_ratio: Optional[float] = None,
) -> Any:
    """
    Load data partitions for a hospital client.

    Returns:
        If return_val is True:
            (trainloader, validationloader, testloader, num_examples)
        If return_val is False (default for backward-compatibility):
            (trainloader, testloader, num_examples)
    """
    data_path = resolve_data_path(None, client_id)
    if return_val:
        trainloader, valloader, testloader = load_hospital_data(
            data_path,
            batch_size=batch_size,
            return_val=True,
            split_seed=split_seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            train_augment=train_augment,
        )
        num_examples = {
            "trainset": len(trainloader.dataset),
            "valset": len(valloader.dataset),
            "testset": len(testloader.dataset),
        }
        return trainloader, valloader, testloader, num_examples
    else:
        trainloader, testloader = load_hospital_data(
            data_path,
            batch_size=batch_size,
            return_val=False,
            split_seed=split_seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            train_augment=train_augment,
        )
        num_examples = {
            "trainset": len(trainloader.dataset),
            "testset": len(testloader.dataset),
        }
        return trainloader, testloader, num_examples
