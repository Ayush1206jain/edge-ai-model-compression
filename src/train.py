"""
train.py — Full training loop for BaselineCNN on CIFAR-10.

What this script does:
  - Trains BaselineCNN using SGD + momentum + weight decay
  - CosineAnnealingLR scheduler for smooth LR decay
  - Logs train/test accuracy and loss per epoch
  - Saves the best checkpoint (by test accuracy) to results/checkpoints/
  - Generates training curve plots (loss + accuracy) to results/training/

Why SGD over Adam?
  SGD with momentum + weight decay generalizes slightly better on CIFAR-10.
  Adam converges faster but often underfits at the tail — well-documented
  in the "Marginal Value of Momentum" paper. For edge AI interviews, knowing
  this tradeoff is more valuable than just picking Adam blindly.

Usage:
    py -3.12 src/train.py
    py -3.12 src/train.py --epochs 20 --lr 0.1 --batch-size 128
"""

import os
import sys
import time
import argparse
import json

import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — works without a display
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from model import BaselineCNN
from data_loader import get_cifar10_loaders

# ── Output directories ────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
TRAINING_DIR = os.path.join(RESULTS_DIR, "training")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(TRAINING_DIR, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

class AverageMeter:
    """
    Tracks running average of a metric (loss or accuracy) over an epoch.
    Avoids accumulating a giant list and summing at the end.
    """
    def __init__(self, name: str):
        self.name = name
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count > 0 else 0.0


def accuracy(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Top-1 accuracy as a percentage.
    outputs: raw logits (B, num_classes)
    targets: ground-truth class indices (B,)
    """
    _, predicted = outputs.max(dim=1)
    correct = predicted.eq(targets).sum().item()
    return 100.0 * correct / targets.size(0)


# ── Training and evaluation loops ─────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device, epoch, total_epochs):
    """
    Run one full pass over the training set.
    Returns: (avg_loss, avg_accuracy)
    """
    model.train()
    loss_meter = AverageMeter("loss")
    acc_meter = AverageMeter("acc")

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        # ── Forward ──────────────────────────────────────────────────────
        outputs = model(images)
        loss = criterion(outputs, labels)

        # ── Backward ─────────────────────────────────────────────────────
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # ── Metrics ──────────────────────────────────────────────────────
        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(accuracy(outputs, labels), batch_size)

        # Progress print every 100 batches
        if (batch_idx + 1) % 100 == 0 or (batch_idx + 1) == len(loader):
            print(
                f"  Epoch [{epoch:>2}/{total_epochs}] "
                f"Batch [{batch_idx+1:>3}/{len(loader)}] "
                f"Loss: {loss_meter.avg:.4f}  "
                f"Acc: {acc_meter.avg:.2f}%",
                end="\r"
            )

    print()  # newline after \r
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """
    Evaluate model on a data loader (no gradient computation).
    Returns: (avg_loss, avg_accuracy)
    """
    model.eval()
    loss_meter = AverageMeter("loss")
    acc_meter = AverageMeter("acc")

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_size = images.size(0)
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(accuracy(outputs, labels), batch_size)

    return loss_meter.avg, acc_meter.avg


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_training_curves(history: dict, save_dir: str):
    """
    Generate two side-by-side plots:
      Left:  Training vs test loss over epochs
      Right: Training vs test accuracy over epochs
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("BaselineCNN Training — CIFAR-10", fontsize=14, fontweight="bold")

    # ── Loss plot ─────────────────────────────────────────────────────────
    ax1.plot(epochs, history["train_loss"], label="Train Loss", color="#4C72B0", linewidth=2)
    ax1.plot(epochs, history["test_loss"], label="Test Loss", color="#DD8452", linewidth=2, linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # ── Accuracy plot ──────────────────────────────────────────────────────
    ax2.plot(epochs, history["train_acc"], label="Train Acc", color="#4C72B0", linewidth=2)
    ax2.plot(epochs, history["test_acc"], label="Test Acc", color="#DD8452", linewidth=2, linestyle="--")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy Curve")
    ax2.legend()
    ax2.grid(alpha=0.3)

    # Mark best test accuracy
    best_epoch = history["test_acc"].index(max(history["test_acc"])) + 1
    best_acc = max(history["test_acc"])
    ax2.axvline(x=best_epoch, color="green", linestyle=":", alpha=0.7)
    ax2.annotate(
        f"Best: {best_acc:.2f}%\n(epoch {best_epoch})",
        xy=(best_epoch, best_acc),
        xytext=(best_epoch + 1, best_acc - 5),
        fontsize=8,
        color="green",
        arrowprops=dict(arrowstyle="->", color="green", lw=1)
    )

    plt.tight_layout()
    save_path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ── Main training orchestration ───────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train BaselineCNN on CIFAR-10")
    parser.add_argument("--epochs",     type=int,   default=20,   help="Number of training epochs")
    parser.add_argument("--lr",         type=float, default=0.1,  help="Initial learning rate")
    parser.add_argument("--batch-size", type=int,   default=128,  help="Mini-batch size")
    parser.add_argument("--momentum",   type=float, default=0.9,  help="SGD momentum")
    parser.add_argument("--weight-decay", type=float, default=5e-4, help="L2 weight decay")
    parser.add_argument("--workers",    type=int,   default=0,    help="DataLoader worker threads")
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Device ────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 60)
    print("  Day 2 — Training BaselineCNN on CIFAR-10")
    print("=" * 60)
    print(f"  Device      : {device}")
    print(f"  Epochs      : {args.epochs}")
    print(f"  LR          : {args.lr}  (CosineAnnealing to 0)")
    print(f"  Batch size  : {args.batch_size}")
    print(f"  Momentum    : {args.momentum}")
    print(f"  Weight decay: {args.weight_decay}")
    print("=" * 60 + "\n")

    # ── Data ──────────────────────────────────────────────────────────────
    print("[1/5] Loading data loaders...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=args.batch_size,
        num_workers=args.workers,
        augment_train=True,
    )
    print(f"  Train batches : {len(train_loader)}")
    print(f"  Test batches  : {len(test_loader)}\n")

    # ── Model ─────────────────────────────────────────────────────────────
    print("[2/5] Building model...")
    model = BaselineCNN(num_classes=10).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}\n")

    # ── Loss + Optimizer + Scheduler ──────────────────────────────────────
    print("[3/5] Setting up optimizer and scheduler...")

    # Cross-entropy loss — standard for multi-class classification
    # Internally applies log-softmax + negative log-likelihood
    criterion = nn.CrossEntropyLoss()

    # SGD with momentum + weight decay
    # momentum: accumulates gradient direction — speeds up convergence and
    #           dampens oscillations in narrow valleys of the loss surface
    # weight_decay: L2 regularization — penalizes large weights,
    #               helps prevent overfitting without explicit dropout tricks
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True,    # Nesterov momentum: slightly better than standard momentum
    )

    # CosineAnnealingLR: smoothly decays LR from `lr` to 0 following a cosine curve
    # Better than StepLR (sudden drops) — avoids sharp loss spikes when LR drops
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=0.0
    )

    print(f"  Optimizer : SGD (Nesterov momentum={args.momentum}, wd={args.weight_decay})")
    print(f"  Scheduler : CosineAnnealingLR (T_max={args.epochs})\n")

    # ── Training Loop ─────────────────────────────────────────────────────
    print("[4/5] Training...")
    print("-" * 60)

    history = {
        "train_loss": [], "train_acc": [],
        "test_loss": [],  "test_acc": [],
        "lr": [],
    }

    best_test_acc = 0.0
    best_checkpoint_path = os.path.join(CHECKPOINT_DIR, "baseline_best.pt")
    total_start = time.time()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        # Train
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs
        )

        # Evaluate on test set
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        # Step the scheduler after each epoch
        scheduler.step()

        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["lr"].append(current_lr)

        epoch_time = time.time() - epoch_start

        # Save best model
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "test_acc": test_acc,
                "args": vars(args),
            }, best_checkpoint_path)
            star = " <-- BEST"
        else:
            star = ""

        print(
            f"  Epoch {epoch:>2}/{args.epochs}  "
            f"LR: {current_lr:.5f}  "
            f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.2f}%  "
            f"Test Loss: {test_loss:.4f}  Test Acc: {test_acc:.2f}%  "
            f"({epoch_time:.1f}s){star}"
        )

    # ── Final summary ──────────────────────────────────────────────────────
    total_time = time.time() - total_start
    print("-" * 60)
    print(f"\n[5/5] Training complete!")
    print(f"  Total time      : {total_time/60:.1f} minutes")
    print(f"  Best test acc   : {best_test_acc:.2f}%")
    print(f"  Best checkpoint : {best_checkpoint_path}")

    # Save history as JSON (used by Day 3 benchmarking)
    history_path = os.path.join(TRAINING_DIR, "training_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  History saved   : {history_path}")

    # Save final model (last epoch — may differ from best)
    final_path = os.path.join(CHECKPOINT_DIR, "baseline_final.pt")
    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "test_acc": history["test_acc"][-1],
        "args": vars(args),
    }, final_path)
    print(f"  Final model     : {final_path}")

    # Plot training curves
    plot_training_curves(history, TRAINING_DIR)

    # ── Summary table ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  TRAINING SUMMARY")
    print("=" * 60)
    print(f"  {'Metric':<25} {'Value':>15}")
    print(f"  {'-'*40}")
    print(f"  {'Best Test Accuracy':<25} {best_test_acc:>14.2f}%")
    print(f"  {'Final Train Accuracy':<25} {history['train_acc'][-1]:>14.2f}%")
    print(f"  {'Final Test Loss':<25} {history['test_loss'][-1]:>15.4f}")
    print(f"  {'Total Epochs':<25} {args.epochs:>15}")
    print(f"  {'Total Training Time':<25} {total_time/60:>13.1f}m")
    print("=" * 60)
    print("\nDay 2 complete. Run src/benchmark.py (Day 3) next.\n")


if __name__ == "__main__":
    main()
