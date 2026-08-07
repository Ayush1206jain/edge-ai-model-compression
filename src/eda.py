"""
eda.py — Exploratory Data Analysis for CIFAR-10.

Generates:
  results/eda/class_distribution.png  — bar chart of train/test class counts
  results/eda/sample_images.png       — 5×5 grid of sample images with labels
  results/eda/normalization_stats.txt — per-channel mean/std for normalization

Run:
    python src/eda.py
"""

import os
import torch
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from collections import Counter

# ── Output directory ──────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "eda")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ── CIFAR-10 class names ──────────────────────────────────────────────────────
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def load_raw_datasets():
    """Load CIFAR-10 without normalization (raw pixel values for stats)."""
    raw_transform = transforms.ToTensor()
    train_dataset = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=True, download=True, transform=raw_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=DATA_DIR, train=False, download=True, transform=raw_transform
    )
    return train_dataset, test_dataset


def compute_normalization_stats(dataset):
    """
    Compute per-channel mean and std over the entire dataset.
    Used to set the normalization constants for training transforms.
    """
    loader = torch.utils.data.DataLoader(dataset, batch_size=1000, shuffle=False)
    mean = torch.zeros(3)
    std = torch.zeros(3)
    total = 0

    for images, _ in loader:
        # images: (B, C, H, W)
        batch_samples = images.size(0)
        # Flatten H×W for each channel
        images = images.view(batch_samples, 3, -1)
        mean += images.mean(dim=2).sum(dim=0)
        std += images.std(dim=2).sum(dim=0)
        total += batch_samples

    mean /= total
    std /= total
    return mean.numpy(), std.numpy()


def plot_class_distribution(train_dataset, test_dataset):
    """Bar chart of per-class sample counts in train and test splits."""
    train_counts = Counter(train_dataset.targets)
    test_counts = Counter(test_dataset.targets)

    train_vals = [train_counts[i] for i in range(10)]
    test_vals = [test_counts[i] for i in range(10)]

    x = np.arange(10)
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))
    bars1 = ax.bar(x - width / 2, train_vals, width, label="Train", color="#4C72B0", alpha=0.85)
    bars2 = ax.bar(x + width / 2, test_vals, width, label="Test", color="#DD8452", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=20, ha="right", fontsize=10)
    ax.set_ylabel("Number of Images", fontsize=12)
    ax.set_title("CIFAR-10 Class Distribution (Train vs Test)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim(0, max(train_vals) * 1.15)

    # Annotate bars with counts
    for bar in bars1:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f"{int(bar.get_height()):,}",
            ha="center", va="bottom", fontsize=8
        )
    for bar in bars2:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f"{int(bar.get_height()):,}",
            ha="center", va="bottom", fontsize=8
        )

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, "class_distribution.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_sample_images(dataset, grid_rows=5, grid_cols=5):
    """5×5 grid of randomly sampled CIFAR-10 images with class labels."""
    indices = np.random.choice(len(dataset), grid_rows * grid_cols, replace=False)

    fig = plt.figure(figsize=(10, 10))
    fig.suptitle("CIFAR-10 Sample Images", fontsize=16, fontweight="bold", y=1.01)
    gs = gridspec.GridSpec(grid_rows, grid_cols, figure=fig, hspace=0.4, wspace=0.3)

    for idx, sample_idx in enumerate(indices):
        image, label = dataset[sample_idx]
        # image is a tensor (C, H, W) in [0, 1] — permute for matplotlib
        img_np = image.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1)

        row, col = divmod(idx, grid_cols)
        ax = fig.add_subplot(gs[row, col])
        ax.imshow(img_np)
        ax.set_title(CLASSES[label], fontsize=8, fontweight="bold", pad=2)
        ax.axis("off")

    save_path = os.path.join(RESULTS_DIR, "sample_images.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    print("\n" + "=" * 55)
    print("  CIFAR-10 Exploratory Data Analysis")
    print("=" * 55)

    print("\n[1/4] Loading datasets...")
    train_dataset, test_dataset = load_raw_datasets()
    print(f"  Train size : {len(train_dataset):,} images")
    print(f"  Test size  : {len(test_dataset):,} images")
    print(f"  Classes    : {CLASSES}")

    print("\n[2/4] Computing normalization statistics...")
    mean, std = compute_normalization_stats(train_dataset)
    print(f"  Per-channel mean : {mean.round(4).tolist()}")
    print(f"  Per-channel std  : {std.round(4).tolist()}")

    stats_path = os.path.join(RESULTS_DIR, "normalization_stats.txt")
    with open(stats_path, "w") as f:
        f.write("CIFAR-10 Normalization Statistics\n")
        f.write("Computed from training set (50,000 images)\n\n")
        f.write(f"mean = {mean.round(4).tolist()}\n")
        f.write(f"std  = {std.round(4).tolist()}\n\n")
        f.write("Use in transforms.Normalize(mean=mean, std=std)\n")
    print(f"  Saved: {stats_path}")

    print("\n[3/4] Plotting class distribution...")
    plot_class_distribution(train_dataset, test_dataset)

    print("\n[4/4] Plotting sample images...")
    plot_sample_images(train_dataset)

    print("\n" + "=" * 55)
    print("  EDA complete. Results saved to results/eda/")
    print("=" * 55 + "\n")

    # Key insight for Day 2 training
    print("Key insight: CIFAR-10 is perfectly balanced (5,000 train / 1,000 test")
    print("per class), so we can use simple accuracy as our primary metric")
    print("without worrying about class imbalance.\n")


if __name__ == "__main__":
    main()
