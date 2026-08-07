"""
model.py — Baseline CNN for Edge-Optimized CNN project.

Architecture: 4 conv blocks (Conv → BatchNorm → ReLU → MaxPool)
              followed by a 2-layer FC head.

Design rationale:
- Deliberately simple: ~1.2M params — gives headroom to show
  improvement through quantization and pruning in later days.
- Doubling-channels pattern: 32 → 64 → 128 → 256 (standard practice
  to preserve representational capacity as spatial dims shrink).
- BatchNorm before ReLU: canonical order for training stability.
- AdaptiveAvgPool2d(1): collapses any spatial size to 1×1,
  making the architecture resolution-agnostic.
"""

import torch
import torch.nn as nn
from thop import profile, clever_format


class BaselineCNN(nn.Module):
    """
    4-block CNN baseline for CIFAR-10 (10-class classification).

    Block pattern:
        Conv2d → BatchNorm2d → ReLU → MaxPool2d

    Channel progression: 3 → 32 → 64 → 128 → 256
    Final spatial size before pooling: 2×2 (for 32×32 input)
    """

    def __init__(self, num_classes: int = 10):
        super(BaselineCNN, self).__init__()

        # ── Convolutional Blocks ──────────────────────────────────────────
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 32×32 → 16×16
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 16×16 → 8×8
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 8×8 → 4×4
        )

        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 4×4 → 2×2
        )

        # ── Global Average Pool ───────────────────────────────────────────
        # Collapses 2×2 spatial dims to 1×1 — resolution-agnostic
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)

        # ── Classifier Head ───────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.global_avg_pool(x)
        x = self.classifier(x)
        return x


# ── Utility: model summary ────────────────────────────────────────────────────

def print_model_summary(model: nn.Module, input_size: tuple = (1, 3, 32, 32)):
    """
    Print a concise model summary including:
      - Total parameters
      - Trainable parameters
      - FLOPs (via thop)
    """
    device = next(model.parameters()).device
    dummy_input = torch.randn(*input_size).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Count FLOPs using thop
    macs, params = profile(model, inputs=(dummy_input,), verbose=False)
    macs, params = clever_format([macs, params], "%.3f")

    print("=" * 55)
    print(f"  Model         : {model.__class__.__name__}")
    print(f"  Input shape   : {list(input_size)}")
    print(f"  Total params  : {total_params:,}")
    print(f"  Trainable     : {trainable_params:,}")
    print(f"  MACs (FLOPs/2): {macs}")
    print("=" * 55)


if __name__ == "__main__":
    model = BaselineCNN(num_classes=10)
    print_model_summary(model)
