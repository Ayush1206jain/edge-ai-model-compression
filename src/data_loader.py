"""
data_loader.py — Reusable CIFAR-10 data loading utilities.

Provides:
  get_cifar10_loaders() — returns (train_loader, test_loader) with standard
                          augmentation for training and clean transforms for eval.

Normalization constants:
  mean = [0.4914, 0.4822, 0.4465]
  std  = [0.2470, 0.2435, 0.2616]
  (Computed empirically from CIFAR-10 training set in eda.py)
"""

import os
import torch
import torchvision
import torchvision.transforms as transforms

# ── Constants ─────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

# Standard CIFAR-10 normalization (computed in eda.py)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def get_cifar10_loaders(
    batch_size: int = 128,
    num_workers: int = 2,
    data_dir: str = DATA_DIR,
    augment_train: bool = True,
):
    """
    Returns (train_loader, test_loader) for CIFAR-10.

    Training transforms (when augment_train=True):
      - RandomCrop(32, padding=4)  — standard CIFAR augmentation
      - RandomHorizontalFlip       — horizontal flip
      - Normalize                  — zero-mean, unit-std per channel

    Test transforms (always):
      - Normalize only (no random augmentation)

    Args:
        batch_size:    mini-batch size for both loaders
        num_workers:   DataLoader worker threads
        data_dir:      directory to download/cache CIFAR-10
        augment_train: whether to apply random augmentation to training set

    Returns:
        train_loader, test_loader
    """
    os.makedirs(data_dir, exist_ok=True)

    # ── Transforms ────────────────────────────────────────────────────────
    if augment_train:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    # ── Datasets ──────────────────────────────────────────────────────────
    train_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    # ── Loaders ───────────────────────────────────────────────────────────
    # pin_memory=True → faster CPU→GPU transfer when using CUDA
    pin = torch.cuda.is_available()

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )

    return train_loader, test_loader


def get_calibration_loader(
    num_samples: int = 1000,
    batch_size: int = 64,
    data_dir: str = DATA_DIR,
):
    """
    Returns a small subset of the training set for PTQ calibration (Day 5).
    Uses NO random augmentation — calibration needs stable activation ranges.
    """
    clean_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    full_train = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=clean_transform
    )

    # Take a fixed subset (first num_samples for reproducibility)
    indices = list(range(num_samples))
    subset = torch.utils.data.Subset(full_train, indices)

    return torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False)


if __name__ == "__main__":
    train_loader, test_loader = get_cifar10_loaders()
    print(f"Train batches : {len(train_loader)}")
    print(f"Test batches  : {len(test_loader)}")

    # Quick sanity check
    images, labels = next(iter(train_loader))
    print(f"Batch shape   : {images.shape}")
    print(f"Labels sample : {labels[:8].tolist()}")
    print(f"Pixel range   : [{images.min():.3f}, {images.max():.3f}]")
