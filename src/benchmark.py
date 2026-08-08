"""
benchmark.py —  Full baseline benchmark for BaselineCNN.

Measures and records:
  1. Model size (MB) — checkpoint file size on disk
  2. Parameter count — total trainable parameters
  3. FLOPs (MACs) — multiply-accumulate operations via thop
  4. Inference latency (ms/image) — single image, CPU, averaged over 200 runs
  5. Throughput (images/sec) — batch inference
  6. Test accuracy — loaded from saved best checkpoint

Why benchmark methodology matters:
  - Single measurement of latency is noisy — CPU frequency scaling, OS scheduler jitter
  - We use warm-up runs first (forces CPU to max freq, warms caches)
  - Then average 200 timed runs for a stable estimate
  - This is the same methodology used in ML hardware papers

Usage:
    py -3.12 src/benchmark.py
    py -3.12 src/benchmark.py --threads 1   # simulate single-core edge device
    py -3.12 src/benchmark.py --checkpoint results/checkpoints/baseline_best.pt
"""

import os
import sys
import time
import json
import argparse

import torch
import torch.nn as nn
from thop import profile, clever_format

sys.path.insert(0, os.path.dirname(__file__))
from model import BaselineCNN
from data_loader import get_cifar10_loaders

# ── Output directories ────────────────────────────────────────────────────────
RESULTS_DIR   = os.path.join(os.path.dirname(__file__), "..", "results")
CHECKPOINT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
BENCHMARK_DIR  = os.path.join(RESULTS_DIR, "benchmarks")
os.makedirs(BENCHMARK_DIR, exist_ok=True)


# ── Benchmark helpers ─────────────────────────────────────────────────────────

def get_model_size_mb(filepath: str) -> float:
    """File size of checkpoint on disk in megabytes."""
    return os.path.getsize(filepath) / (1024 ** 2)


def get_param_size_mb(model: nn.Module) -> float:
    """
    Theoretical size of model parameters in MB (FP32).
    Each parameter is a 32-bit float = 4 bytes.
    This is the lower bound — actual .pt files are larger due to
    optimizer state, metadata, and pickle overhead.
    """
    total_params = sum(p.numel() for p in model.parameters())
    return total_params * 4 / (1024 ** 2)


def count_parameters(model: nn.Module) -> int:
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_flops(model: nn.Module, input_size=(1, 3, 32, 32)) -> tuple:
    """
    Count MACs (Multiply-Accumulate Operations) using thop.
    MACs = FLOPs / 2 (each MAC = 1 multiply + 1 add = 2 FLOPs).

    Returns: (macs_raw, params_raw, macs_formatted_str)
    """
    dummy_input = torch.randn(*input_size)
    model.eval()
    with torch.no_grad():
        macs, params = profile(model, inputs=(dummy_input,), verbose=False)
    macs_str, _ = clever_format([macs, params], "%.3f")
    return int(macs), int(params), macs_str


def measure_latency(
    model: nn.Module,
    device: torch.device,
    warmup_runs: int = 20,
    timed_runs: int = 200,
    input_size=(1, 3, 32, 32),
) -> dict:
    """
    Measure single-image inference latency in milliseconds.

    Methodology:
      1. Warmup runs: first N runs are discarded — they force the CPU to
         reach max frequency (CPU frequency scaling) and warm the instruction cache.
      2. Timed runs: average of M runs gives a stable latency estimate.
         Using time.perf_counter() — highest resolution timer available in Python.

    Returns:
        dict with mean_ms, min_ms, max_ms, std_ms
    """
    model.eval()
    dummy_input = torch.randn(*input_size).to(device)
    times = []

    with torch.no_grad():
        # ── Warm-up (not timed) ───────────────────────────────────────────
        for _ in range(warmup_runs):
            _ = model(dummy_input)

        # ── Timed runs ────────────────────────────────────────────────────
        for _ in range(timed_runs):
            start = time.perf_counter()
            _ = model(dummy_input)
            end = time.perf_counter()
            times.append((end - start) * 1000)  # convert to ms

    import statistics
    return {
        "mean_ms": round(statistics.mean(times), 4),
        "min_ms":  round(min(times), 4),
        "max_ms":  round(max(times), 4),
        "std_ms":  round(statistics.stdev(times), 4),
    }


def measure_throughput(
    model: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    num_batches: int = 20,
    input_size=(3, 32, 32),
) -> float:
    """
    Measure batch throughput in images/second.
    Useful for server-side inference comparisons (not single-image latency).
    """
    model.eval()
    dummy_batch = torch.randn(batch_size, *input_size).to(device)
    total_images = 0
    total_time = 0.0

    with torch.no_grad():
        # Warmup
        for _ in range(5):
            _ = model(dummy_batch)

        # Timed
        for _ in range(num_batches):
            start = time.perf_counter()
            _ = model(dummy_batch)
            elapsed = time.perf_counter() - start
            total_time += elapsed
            total_images += batch_size

    return round(total_images / total_time, 1)


@torch.no_grad()
def measure_accuracy(model: nn.Module, loader, device: torch.device) -> float:
    """Top-1 accuracy on the test set."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
    return round(100.0 * correct / total, 2)


# ── Main benchmark runner ──────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark BaselineCNN")
    parser.add_argument(
        "--checkpoint",
        default=os.path.join(CHECKPOINT_DIR, "baseline_best.pt"),
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--threads", type=int, default=None,
        help="Number of CPU threads (1 = simulate single-core edge device)"
    )
    parser.add_argument(
        "--warmup", type=int, default=20,
        help="Number of warm-up inference runs before timing"
    )
    parser.add_argument(
        "--runs", type=int, default=200,
        help="Number of timed inference runs for latency averaging"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Thread control (edge simulation) ──────────────────────────────────
    if args.threads is not None:
        torch.set_num_threads(args.threads)
        thread_info = f"{args.threads} thread(s) [edge simulation]"
    else:
        thread_info = f"{torch.get_num_threads()} thread(s) [default]"

    # Always benchmark on CPU — edge devices don't have datacenter GPUs
    device = torch.device("cpu")

    print("\n" + "=" * 62)
    print("  Day 3 — Baseline CNN Benchmark")
    print("=" * 62)
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Device     : CPU  ({thread_info})")
    print(f"  Warmup     : {args.warmup} runs")
    print(f"  Timed runs : {args.runs} runs")
    print("=" * 62 + "\n")

    # ── 1. Load model ──────────────────────────────────────────────────────
    print("[1/6] Loading model from checkpoint...")
    if not os.path.exists(args.checkpoint):
        print(f"  ERROR: Checkpoint not found at {args.checkpoint}")
        print("  Run src/train.py first (Day 2) to generate the checkpoint.")
        sys.exit(1)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = BaselineCNN(num_classes=10)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    trained_epoch = checkpoint.get("epoch", "?")
    saved_acc = checkpoint.get("test_acc", "?")
    print(f"  Loaded checkpoint from epoch {trained_epoch}")
    print(f"  Saved test accuracy: {saved_acc:.2f}%\n")

    # ── 2. Model size ──────────────────────────────────────────────────────
    print("[2/6] Measuring model size...")
    checkpoint_size_mb = get_model_size_mb(args.checkpoint)
    param_size_mb = get_param_size_mb(model)
    num_params = count_parameters(model)
    print(f"  Checkpoint file size : {checkpoint_size_mb:.2f} MB")
    print(f"  Param size (FP32)    : {param_size_mb:.2f} MB  (params × 4 bytes)")
    print(f"  Total parameters     : {num_params:,}\n")

    # ── 3. FLOPs ──────────────────────────────────────────────────────────
    print("[3/6] Counting FLOPs (MACs)...")
    macs_raw, params_raw, macs_str = measure_flops(model)
    print(f"  MACs (FLOPs/2)       : {macs_str}  ({macs_raw:,} raw)\n")

    # ── 4. Inference latency ───────────────────────────────────────────────
    print(f"[4/6] Measuring latency ({args.warmup} warmup + {args.runs} timed runs, single image)...")
    latency = measure_latency(
        model, device,
        warmup_runs=args.warmup,
        timed_runs=args.runs
    )
    print(f"  Mean latency : {latency['mean_ms']:.4f} ms/image")
    print(f"  Min  latency : {latency['min_ms']:.4f} ms")
    print(f"  Max  latency : {latency['max_ms']:.4f} ms")
    print(f"  Std dev      : {latency['std_ms']:.4f} ms\n")

    # ── 5. Throughput ──────────────────────────────────────────────────────
    print("[5/6] Measuring throughput (batch_size=64)...")
    throughput = measure_throughput(model, device, batch_size=64)
    print(f"  Throughput   : {throughput:,.1f} images/sec\n")

    # ── 6. Accuracy on test set ────────────────────────────────────────────
    print("[6/6] Evaluating accuracy on CIFAR-10 test set (10,000 images)...")
    _, test_loader = get_cifar10_loaders(batch_size=128, num_workers=0)
    test_acc = measure_accuracy(model, test_loader, device)
    print(f"  Test accuracy : {test_acc:.2f}%\n")

    # ── Compile results ────────────────────────────────────────────────────
    results = {
        "model_name": "BaselineCNN",
        "checkpoint": args.checkpoint,
        "threads": args.threads or torch.get_num_threads(),
        "warmup_runs": args.warmup,
        "timed_runs": args.runs,
        "test_accuracy_pct": test_acc,
        "checkpoint_size_mb": round(checkpoint_size_mb, 3),
        "param_size_mb": round(param_size_mb, 3),
        "num_parameters": num_params,
        "macs_raw": macs_raw,
        "macs_str": macs_str,
        "latency_mean_ms": latency["mean_ms"],
        "latency_min_ms": latency["min_ms"],
        "latency_max_ms": latency["max_ms"],
        "latency_std_ms": latency["std_ms"],
        "throughput_img_per_sec": throughput,
    }

    # Save JSON
    save_path = os.path.join(BENCHMARK_DIR, "baseline_benchmark.json")
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)

    # ── Final summary table ────────────────────────────────────────────────
    print("=" * 62)
    print("  BASELINE BENCHMARK RESULTS")
    print("=" * 62)
    print(f"  {'Metric':<30} {'Value':>20}")
    print(f"  {'-'*50}")
    print(f"  {'Test Accuracy':<30} {test_acc:>19.2f}%")
    print(f"  {'Parameters':<30} {num_params:>20,}")
    print(f"  {'Model size (FP32, params)':<30} {param_size_mb:>18.2f} MB")
    print(f"  {'Checkpoint file size':<30} {checkpoint_size_mb:>18.2f} MB")
    print(f"  {'MACs (FLOPs/2)':<30} {macs_str:>20}")
    print(f"  {'Latency (mean)':<30} {latency['mean_ms']:>17.4f} ms")
    print(f"  {'Latency (std)':<30} {latency['std_ms']:>17.4f} ms")
    print(f"  {'Throughput':<30} {throughput:>14,.1f} img/s")
    print("=" * 62)
    print(f"\n  Results saved to: {save_path}")
    print("\nDay 3 complete. These are your baseline reference numbers.")
    print("All quantization + pruning results (Days 4-8) compared against this.\n")


if __name__ == "__main__":
    main()
