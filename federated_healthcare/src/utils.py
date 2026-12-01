"""
utils.py
========
Data loading and partition utilities for Federated Healthcare Learning.
Loads the split_data.py hospital folders and creates reproducible,
stratified train/validation/test subsets in memory.
"""

import sys
from pathlib import Path
from typing import Tuple, Dict, Any, Union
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
    total_ratio = train_ratio + val_ratio + test_ratio
    if total_ratio <= 0 or min(train_ratio, val_ratio, test_ratio) < 0:
        raise ValueError("Dataset split ratios must be non-negative and have a positive sum.")

    val_ratio /= total_ratio
    test_ratio /= total_ratio
    rng = np.random.RandomState(split_seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    target_array = np.asarray(targets)
    for class_id in sorted(set(targets)):
        class_indices = np.flatnonzero(target_array == class_id)
        rng.shuffle(class_indices)

        val_count = int(round(len(class_indices) * val_ratio))
        test_count = int(round(len(class_indices) * test_ratio))
        if val_count + test_count >= len(class_indices):
            test_count = max(0, len(class_indices) - val_count - 1)
            val_count = min(val_count, max(0, len(class_indices) - test_count - 1))

        val_indices.extend(class_indices[:val_count].tolist())
        test_indices.extend(class_indices[val_count:val_count + test_count].tolist())
        train_indices.extend(class_indices[val_count + test_count:].tolist())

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

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    dataset = ImageFolder(str(train_path), transform=transform)
    if not dataset.samples:
        raise ValueError(f"No supported images found in hospital training folder: {train_path}")

    train_indices, val_indices, test_indices = _stratified_split_indices(
        targets=dataset.targets,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        split_seed=split_seed
    )
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)

    trainloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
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
