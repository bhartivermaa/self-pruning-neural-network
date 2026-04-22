"""
Phase 5: Training Loop
----------------------
- 25 epochs, Adam(lr=1e-3), batch size 128
- Lambda warmup: 0 for epochs 1..3, ramp 4..5, held at target from epoch 6
- Logs ALL loss components (not just total) + train/val accuracy + live sparsity
- Saves checkpoint so Phase 6/7 can evaluate without retraining

Run:
    python phase5_train.py                 # uses LAMBDA_TARGET default (0.1)
    python phase5_train.py --lam 0.5       # override target lambda
    python phase5_train.py --epochs 25     # override epoch count
"""

import argparse
import time
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from phase1_setup import build_loaders, DEVICE, SEED
from phase3_model import SelfPruningMLP
from phase4_losses import classification_loss_fn, lambda_schedule


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_accuracy(model, loader, device):
    """Return (accuracy %, avg classification loss) on a loader. Soft gates."""
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    n_batches = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += classification_loss_fn(logits, y).item()
        n_batches += 1
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    model.train()
    return 100.0 * correct / total, loss_sum / max(n_batches, 1)


@torch.no_grad()
def live_soft_sparsity_pct(model, threshold=1e-2):
    """Fraction of gates with sigmoid(score) < threshold, in %."""
    total = 0
    pruned = 0
    for layer in model.prunable_layers():
        gates = torch.sigmoid(layer.gate_scores)
        total += gates.numel()
        pruned += (gates < threshold).sum().item()
    return 100.0 * pruned / total


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(lambda_target: float, epochs: int = 25, save_dir: str = "runs"):
    # Reproducibility
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    print(f"[config] device={DEVICE}  lambda_target={lambda_target}  epochs={epochs}")
    print(f"[config] warmup=3 epochs, linear ramp over 2 epochs, held from epoch 6")
    print()

    # Data
    train_loader, val_loader, _ = build_loaders()
    print(f"[data] train batches={len(train_loader)}  val batches={len(val_loader)}")

    # Model + optimizer (Adam on ALL parameters — weights, biases, gate_scores)
    model = SelfPruningMLP().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()

    # History — saved as JSON alongside the checkpoint
    history = {
        "lambda_target": lambda_target,
        "epochs": [],
        "lambda_current": [],
        "train_cls_loss": [],
        "train_spar_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_cls_loss": [],
        "live_sparsity_pct": [],
        "epoch_time_s": [],
    }

    # Prepare save path
    save_path = Path(save_dir) / f"lam_{lambda_target:.0e}"
    save_path.mkdir(parents=True, exist_ok=True)

    # ------------------ Training loop ------------------
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        lam = lambda_schedule(epoch, target_lambda=lambda_target,
                              warmup_epochs=3, ramp_epochs=2)

        sum_cls = 0.0
        sum_spar = 0.0
        n_correct = 0
        n_seen = 0
        n_batches = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)

            logits = model(x)
            cls_loss = classification_loss_fn(logits, y)
            spar_loss = model.sparsity_loss()
            total_loss = cls_loss + lam * spar_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            sum_cls += cls_loss.item()
            sum_spar += spar_loss.item()
            n_correct += (logits.argmax(dim=1) == y).sum().item()
            n_seen += y.size(0)
            n_batches += 1

        # End of epoch: aggregate + validate
        avg_cls = sum_cls / n_batches
        avg_spar = sum_spar / n_batches
        train_acc = 100.0 * n_correct / n_seen
        val_acc, val_cls = evaluate_accuracy(model, val_loader, DEVICE)
        live_spar_pct = live_soft_sparsity_pct(model)
        epoch_time = time.time() - epoch_start

        # Log
        print(
            f"ep {epoch:>2d}/{epochs}  "
            f"λ={lam:5.3f}  "
            f"cls={avg_cls:6.4f}  "
            f"spar={avg_spar:6.4f}  "
            f"tr_acc={train_acc:5.2f}%  "
            f"val_acc={val_acc:5.2f}%  "
            f"live_prune={live_spar_pct:5.2f}%  "
            f"({epoch_time:4.1f}s)"
        )

        # Record
        history["epochs"].append(epoch)
        history["lambda_current"].append(lam)
        history["train_cls_loss"].append(avg_cls)
        history["train_spar_loss"].append(avg_spar)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_cls_loss"].append(val_cls)
        history["live_sparsity_pct"].append(live_spar_pct)
        history["epoch_time_s"].append(epoch_time)

    # ------------------ Save ------------------
    ckpt_file = save_path / "model.pt"
    hist_file = save_path / "history.json"
    torch.save({
        "model_state_dict": model.state_dict(),
        "lambda_target": lambda_target,
        "epochs": epochs,
    }, ckpt_file)
    with open(hist_file, "w") as f:
        json.dump(history, f, indent=2)

    print()
    print(f"[summary] final train_acc={history['train_acc'][-1]:.2f}%  "
          f"val_acc={history['val_acc'][-1]:.2f}%  "
          f"live_prune={history['live_sparsity_pct'][-1]:.2f}%")
    print(f"[saved]   {ckpt_file}")
    print(f"[saved]   {hist_file}")
    print("[ok] Phase 5 complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lam", type=float, default=1e-1,
                        help="target lambda (default 0.1)")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--save-dir", type=str, default="runs")
    args = parser.parse_args()
    train(lambda_target=args.lam, epochs=args.epochs, save_dir=args.save_dir)