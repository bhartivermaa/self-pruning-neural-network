"""
Phase 4: Loss Function
----------------------
Two pieces:
  1. Classification loss : nn.CrossEntropyLoss on logits
  2. Sparsity loss       : model.sparsity_loss() — NORMALIZED mean gate value
                           (already implemented in Phase 3)

Total loss = cls_loss + lambda_current * sparsity_loss

Helper `lambda_schedule()` implements the warmup from the action plan:
  epochs 1..3    -> lambda = 0            (pure classification warmup)
  epochs 4..5    -> linear ramp 0 -> target
  epochs 6+      -> lambda = target       (held constant)

This file is library-ish: Phase 5's training loop will `from phase4_losses
import classification_loss_fn, compute_total_loss, lambda_schedule`.
"""

import torch
import torch.nn as nn

from phase3_model import SelfPruningMLP


# ---------------------------------------------------------------------------
# Loss components
# ---------------------------------------------------------------------------
classification_loss_fn = nn.CrossEntropyLoss()


def compute_total_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    model: SelfPruningMLP,
    lambda_current: float,
):
    """Returns (total_loss, cls_loss, spar_loss) — all three must be logged
    separately (plan's "log sparsity + classification loss separately" rule)."""
    cls_loss = classification_loss_fn(logits, targets)
    spar_loss = model.sparsity_loss()
    total_loss = cls_loss + lambda_current * spar_loss
    return total_loss, cls_loss, spar_loss


# ---------------------------------------------------------------------------
# Lambda warmup schedule (plan Phase 5 spec)
# ---------------------------------------------------------------------------
def lambda_schedule(
    epoch: int,
    target_lambda: float,
    warmup_epochs: int = 3,
    ramp_epochs: int = 2,
) -> float:
    """Piecewise lambda schedule.

    epoch is 1-indexed (epoch 1 = first epoch).

    Piece 1: epoch <= warmup_epochs            -> 0
    Piece 2: warmup_epochs < epoch <= warmup+ramp  -> linear 0..target
    Piece 3: epoch > warmup+ramp               -> target
    """
    if epoch <= warmup_epochs:
        return 0.0
    ramp_start = warmup_epochs + 1           # first epoch of the ramp
    ramp_end = warmup_epochs + ramp_epochs   # last epoch of the ramp
    if epoch >= ramp_end + 1:
        return target_lambda
    # Linear interp across ramp_epochs. At ramp_start => 1/ramp_epochs fraction.
    frac = (epoch - warmup_epochs) / ramp_epochs
    return target_lambda * frac


# ---------------------------------------------------------------------------
# Sanity check
# ---------------------------------------------------------------------------
def _loss_sanity_check():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = SelfPruningMLP().to(device)

    # Dummy CIFAR-10-ish batch
    x = torch.randn(32, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (32,), device=device)
    logits = model(x)

    # --- 1. Verify sparsity loss is normalized (should be ~0.88 at init) ---
    spar = model.sparsity_loss()
    print("[sparsity loss]")
    print(f"  value   : {spar.item():.4f}   (expected ~0.88 at init)")
    print(f"  is in [0,1]? {'✓' if 0.0 <= spar.item() <= 1.0 else '✗'}")
    print()

    # --- 2. Classification loss sanity ---
    cls = classification_loss_fn(logits, y)
    print("[classification loss]")
    print(f"  value   : {cls.item():.4f}   (expected ~log(10) ≈ 2.30 at random init)")
    print()

    # --- 3. Total loss behavior across lambda values ---
    print("[total loss = cls + λ * sparsity]")
    print(f"  λ=0.0  : total={cls.item() + 0.0*spar.item():.4f}  "
          f"(pure classification)")
    for lam in [1e-2, 1e-1, 5e-1]:
        total, c, s = compute_total_loss(logits, y, model, lam)
        print(f"  λ={lam:<5}: total={total.item():.4f}  cls={c.item():.4f}  "
              f"spar={s.item():.4f}  λ*spar={lam*s.item():.4f}")
    print()

    # --- 4. Confirm backward still flows into gates (uses total loss) ---
    model.zero_grad()
    total, c, s = compute_total_loss(logits, y, model, lambda_current=0.1)
    total.backward()
    all_ok = True
    print("[grad check on total loss with λ=0.1]")
    for i, layer in enumerate(model.prunable_layers(), start=1):
        g = layer.gate_scores.grad
        ok = g is not None and g.abs().sum().item() > 0
        all_ok = all_ok and ok
        print(f"  fc{i}.gate_scores.grad  sum={g.abs().sum().item():.4f}  "
              f"{'✓' if ok else '✗'}")
    assert all_ok, "gate_scores.grad missing — sparsity loss not contributing"
    print()

    # --- 5. Lambda schedule visualization (plan uses target_lambda=1e-1) ---
    print("[lambda warmup schedule — target=0.1, warmup=3, ramp=2]")
    print(f"  {'epoch':>5s}  {'lambda':>8s}")
    for ep in range(1, 12):
        lam = lambda_schedule(ep, target_lambda=0.1)
        marker = ""
        if ep <= 3:
            marker = " (warmup — pure cls)"
        elif ep <= 5:
            marker = " (linear ramp)"
        else:
            marker = " (held at target)"
        print(f"  {ep:>5d}  {lam:>8.4f}{marker}")
    print()

    # --- 6. Assert schedule hits exactly 0 at warmup and target after ramp ---
    assert lambda_schedule(1, 0.1) == 0.0
    assert lambda_schedule(3, 0.1) == 0.0
    assert abs(lambda_schedule(4, 0.1) - 0.05) < 1e-9   # half-way through ramp
    assert abs(lambda_schedule(5, 0.1) - 0.10) < 1e-9   # end of ramp
    assert lambda_schedule(25, 0.1) == 0.1              # held
    print("[ok] Phase 4 complete. Losses composed correctly, schedule verified.")


if __name__ == "__main__":
    _loss_sanity_check()