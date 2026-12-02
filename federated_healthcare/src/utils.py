"""
utils.py
========
Data loading and partition utilities for Federated Healthcare Learning.
Loads the split_data.py hospital folders and creates reproducible,
stratified train/validation/test subsets in memory.
"""

import sys
from pathlib import Path
from typing import Tuple, Any, Union
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision import transforms

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from paths import resolve_data_path


def _stratified_split_indices(
    targets: list[int],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    split_seed: int
) -> Tuple[list[int], list[int], list[int]]:
    ratios = np.asarray([train_ratio, val_ratio, test_ratio], dtype=np.float64)
    if not np.all(np.isfinite(ratios)) or np.any(ratios <= 0):
        raise ValueError("Train, validation, and test ratios must be finite and positive.")
    ratios /= ratios.sum()
    rng = np.random.RandomState(split_seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    target_array = np.asarray(targets)
    for class_id in sorted(set(targets)):
        class_indices = np.flatnonzero(target_array == class_id)
        if len(class_indices) < 3:
            raise ValueError(
                f"Class {class_id} has {len(class_indices)} image(s); at least "
                "three are required to populate train, validation, and test."
            )
        rng.shuffle(class_indices)

        counts = np.floor(len(class_indices) * ratios).astype(int)
        remainder = len(class_indices) - int(counts.sum())
        fractional = len(class_indices) * ratios - counts
        for index in np.argsort(-fractional)[:remainder]:
            counts[index] += 1

        for empty_index in np.flatnonzero(counts == 0):
            donor_index = int(np.argmax(counts))
            if counts[donor_index] <= 1:
                raise ValueError(
                    f"Cannot stratify class {class_id} across all three partitions."
                )
            counts[donor_index] -= 1
            counts[empty_index] += 1

        train_count, val_count, test_count = (int(value) for value in counts)
        if train_count + val_count + test_count != len(class_indices):
            raise RuntimeError(f"Class {class_id} split counts do not cover the class.")

        train_indices.extend(class_indices[:train_count].tolist())
        val_indices.extend(class_indices[train_count:train_count + val_count].tolist())
        test_indices.extend(class_indices[train_count + val_count:].tolist())

    return train_indices, val_indices, test_indices


def load_hospital_data(
    data_path: Union[str, Path],
    batch_size: int = 32,
    img_size: int = 128,
    return_val: bool = True,
    split_seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
) -> Any:
    """
    Load chest X-ray images from the split_data.py hospital folder:
        data_path/
            train/
                NORMAL/
                PNEUMONIA/

    Train, validation, and test subsets are stratified in memory and do not
    create or depend on manifest/version files.

    Returns:
        If return_val is True (default):
            (trainloader, validationloader, testloader)
        If return_val is False:
            (trainloader, testloader)
    """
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

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    dataset = ImageFolder(str(train_path), transform=transform)
    expected_mapping = {"NORMAL": 0, "PNEUMONIA": 1}
    if dataset.class_to_idx != expected_mapping:
        raise ValueError(
            f"Unexpected class mapping for {data_path}: {dataset.class_to_idx}; "
            f"expected {expected_mapping}."
        )
    if not dataset.samples:
        raise ValueError(f"No supported images found in hospital training folder: {train_path}")

    train_indices, val_indices, test_indices = _stratified_split_indices(
        targets=dataset.targets,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_seed=split_seed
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
    if set.union(*partition_sets) != set(range(len(dataset))):
        raise RuntimeError(f"Data partitions do not cover every image for {data_path}.")
    if sum(map(len, partitions)) != len(dataset):
        raise RuntimeError(f"Partition totals do not match the dataset size for {data_path}.")

    class_names = ("NORMAL", "PNEUMONIA")
    targets = np.asarray(dataset.targets)
    total_counts = {
        class_name: int(np.count_nonzero(targets == dataset.class_to_idx[class_name]))
        for class_name in class_names
    }
    print(
        f"[DataSplit] {data_path} | Total: NORMAL={total_counts['NORMAL']}, "
        f"PNEUMONIA={total_counts['PNEUMONIA']}, samples={len(dataset)}"
    )
    for partition_name, indices in zip(("train", "validation", "test"), partitions):
        counts = {
            class_name: int(np.count_nonzero(targets[indices] == dataset.class_to_idx[class_name]))
            for class_name in class_names
        }
        ratio = len(indices) / len(dataset)
        print(
            f"[DataSplit] {data_path.name} {partition_name}: "
            f"NORMAL={counts['NORMAL']}, PNEUMONIA={counts['PNEUMONIA']}, "
            f"samples={len(indices)}, ratio={ratio:.4f}"
        )

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    generator = torch.Generator()
    generator.manual_seed(split_seed)
    trainloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )
    valloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    testloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    if return_val:
        return trainloader, valloader, testloader
    else:
        return trainloader, testloader


def load_partitions(
    client_id: str = "Hospital_A",
    batch_size: int = 32,
    return_val: bool = False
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
            return_val=True
        )
        num_examples = {
            "trainset": len(trainloader.dataset),
            "valset": len(valloader.dataset),
            "testset": len(testloader.dataset)
        }
        return trainloader, valloader, testloader, num_examples
    else:
        trainloader, testloader = load_hospital_data(
            data_path,
            batch_size=batch_size,
            return_val=False
        )
        num_examples = {
            "trainset": len(trainloader.dataset),
            "testset": len(testloader.dataset)
        }
        return trainloader, testloader, num_examples
