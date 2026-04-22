"""
Phase 1: Setup & Preparation
Loads CIFAR-10, splits 45k/5k/10k, normalizes, builds DataLoaders,
picks device, fixes seeds.
"""

import random
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# ---- Reproducibility ----
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ---- Device ----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Data constants ----
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)
DATA_ROOT    = "./data"
BATCH_SIZE   = 128

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])


def build_loaders(batch_size: int = BATCH_SIZE, num_workers: int = 2):
    """Return (train_loader, val_loader, test_loader).

    - 50k CIFAR-10 train set is split 45k / 5k using a seeded generator.
    - 10k test set is returned separately; do not use it until Phase 7.
    """
    full_train = datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=True, transform=transform
    )
    test_set = datasets.CIFAR10(
        root=DATA_ROOT, train=False, download=True, transform=transform
    )

    gen = torch.Generator().manual_seed(SEED)
    train_set, val_set = random_split(full_train, [45_000, 5_000], generator=gen)

    pin = DEVICE.type == "cuda"
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin)
    val_loader   = DataLoader(val_set,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print(f"[device] {DEVICE}")
    print(f"[seed]   {SEED}")

    train_loader, val_loader, test_loader = build_loaders()

    print(f"[sizes]  train={len(train_loader.dataset)}  "
          f"val={len(val_loader.dataset)}  test={len(test_loader.dataset)}")

    # Sanity check: grab one batch, inspect shape + normalization
    xb, yb = next(iter(train_loader))
    print(f"[batch]  x.shape={tuple(xb.shape)}  y.shape={tuple(yb.shape)}")
    print(f"[batch]  x.dtype={xb.dtype}  x.mean={xb.mean():.4f}  x.std={xb.std():.4f}")
    print(f"[batch]  y.min={yb.min().item()}  y.max={yb.max().item()}  (should be 0..9)")
    print("[ok] Phase 1 complete.")