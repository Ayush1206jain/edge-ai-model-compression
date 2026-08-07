"""
verify_setup.py — environment verification script.

Run this first to confirm all required packages are installed and
the baseline model + data pipeline are working correctly before Day 2.

Note: Uses ASCII-only output for Windows terminal compatibility.

Usage:
    python src/verify_setup.py
"""

import sys


def check_import(package_name, import_name=None):
    """Try to import a package and report pass/fail."""
    import_name = import_name or package_name
    try:
        mod = __import__(import_name)
        version = getattr(mod, "__version__", "unknown")
        print(f"  [OK]   {package_name:<20} v{version}")
        return True
    except ImportError:
        print(f"  [FAIL] {package_name:<20} NOT FOUND - install with: pip install {package_name}")
        return False


def main():
    print("\n" + "=" * 55)
    print("  Edge-Optimized CNN — Environment Check")
    print("=" * 55)

    # ── 1. Package Checks ─────────────────────────────────────────────────
    print("\n[1/4] Checking required packages...")
    all_ok = True
    all_ok &= check_import("torch")
    all_ok &= check_import("torchvision")
    all_ok &= check_import("onnxruntime")
    all_ok &= check_import("thop")
    all_ok &= check_import("matplotlib")
    all_ok &= check_import("numpy")

    if not all_ok:
        print("\n  Some packages are missing. Run:")
        print("  pip install torch torchvision onnxruntime thop matplotlib numpy")
        sys.exit(1)

    # ── 2. Device Check ───────────────────────────────────────────────────
    import torch
    print(f"\n[2/4] Checking device availability...")
    print(f"  PyTorch version : {torch.__version__}")
    print(f"  CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU             : {torch.cuda.get_device_name(0)}")
    else:
        print("  Using           : CPU (CIFAR-10 training is feasible on CPU)")

    # ── 3. Model Instantiation Check ──────────────────────────────────────
    print(f"\n[3/4] Checking baseline model...")
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from model import BaselineCNN, print_model_summary

    model = BaselineCNN(num_classes=10)
    print_model_summary(model)

    # Forward pass smoke test
    dummy = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (4, 10), f"Expected output shape (4, 10), got {out.shape}"
    print("  Forward pass    : [OK] output shape (4, 10)")

    # ── 4. Data Loader Check ──────────────────────────────────────────────
    print(f"\n[4/4] Checking data loader (downloads CIFAR-10 if not cached)...")
    from data_loader import get_cifar10_loaders
    train_loader, test_loader = get_cifar10_loaders(batch_size=64, num_workers=0)
    batch_images, batch_labels = next(iter(train_loader))
    print(f"  Train batches   : {len(train_loader)}")
    print(f"  Test batches    : {len(test_loader)}")
    print(f"  Batch shape     : {list(batch_images.shape)}")
    print(f"  Label range     : [{batch_labels.min().item()}, {batch_labels.max().item()}]")

    print("\n" + "=" * 55)
    print("  All checks passed! Ready for Day 2 - Training.")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
