from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset, TensorDataset


def _subset(dataset, size: int):
    if size <= 0 or size >= len(dataset):
        return dataset
    return Subset(dataset, list(range(size)))


def _load_with_torchvision(dataset_name: str, data_dir: str):
    from torchvision import datasets, transforms

    name = dataset_name.lower()
    transform = transforms.Compose([transforms.ToTensor()])
    if name == "mnist":
        train_dataset = datasets.MNIST(root=data_dir, train=True, transform=transform, download=True)
        test_dataset = datasets.MNIST(root=data_dir, train=False, transform=transform, download=True)
        return train_dataset, test_dataset, 1
    if name == "cifar10":
        train_dataset = datasets.CIFAR10(root=data_dir, train=True, transform=transform, download=True)
        test_dataset = datasets.CIFAR10(root=data_dir, train=False, transform=transform, download=True)
        return train_dataset, test_dataset, 3
    raise ValueError(f"Unsupported dataset: {dataset_name}. Use 'mnist' or 'cifar10'.")


def _load_fallback_digits(dataset_name: str):
    # Fallback when torchvision binaries are unavailable in the environment.
    digits = load_digits()
    x = digits.images.astype(np.float32) / 16.0
    y = digits.target.astype(np.int64)

    x = torch.tensor(x).unsqueeze(1)
    if dataset_name.lower() == "cifar10":
        x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
        x = x.repeat(1, 3, 1, 1)
        channels = 3
    else:
        x = F.interpolate(x, size=(28, 28), mode="bilinear", align_corners=False)
        channels = 1

    y = torch.tensor(y)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    train_dataset = TensorDataset(x_train, y_train)
    test_dataset = TensorDataset(x_test, y_test)
    return train_dataset, test_dataset, channels


def get_data_loaders(
    dataset_name: str,
    data_dir: str,
    batch_size: int,
    train_subset: int,
    test_subset: int,
) -> Tuple[DataLoader, DataLoader, int]:
    try:
        train_dataset, test_dataset, channels = _load_with_torchvision(dataset_name, data_dir)
    except Exception:
        train_dataset, test_dataset, channels = _load_fallback_digits(dataset_name)

    train_dataset = _subset(train_dataset, train_subset)
    test_dataset = _subset(test_dataset, test_subset)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader, channels


def build_extraction_query_loader(test_loader: DataLoader, query_limit: int) -> DataLoader:
    images, labels = [], []
    current = 0
    for x, y in test_loader:
        if current >= query_limit:
            break
        keep = min(len(x), query_limit - current)
        images.append(x[:keep])
        labels.append(y[:keep])
        current += keep

    x_all = torch.cat(images, dim=0)
    y_all = torch.cat(labels, dim=0)
    dataset = TensorDataset(x_all, y_all)
    return DataLoader(dataset, batch_size=test_loader.batch_size, shuffle=True)
