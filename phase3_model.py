"""
Phase 3: Self-Pruning MLP for CIFAR-10
--------------------------------------
Three stacked PrunableLinear layers. Also exposes:
  - model.sparsity_loss()  -> normalized mean gate value in [0, 1]
  - model.count_gates()    -> total gate count across all prunable layers
  - model.gate_statistics() -> per-layer gate stats for logging

Architecture gate count sanity check:
    L1: 3072 * 512  = 1,572,864
    L2:  512 * 256  =   131,072
    L3:  256 *  10  =     2,560
    TOTAL           = 1,706,496   (plan said "~1,706,000" ✓)
"""

import torch
import torch.nn as nn

from phase2_prunable_layer import PrunableLinear


class SelfPruningMLP(nn.Module):
    """MLP on flattened CIFAR-10. Every Linear is a PrunableLinear."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = PrunableLinear(3 * 32 * 32, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, num_classes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)            # raw logits; CrossEntropyLoss applies softmax
        return x

    # ------------------------------------------------------------------
    # Sparsity utilities — used by training (Phase 4/5) and eval (Phase 7)
    # ------------------------------------------------------------------
    def prunable_layers(self):
        """Yield every PrunableLinear in the model (in definition order)."""
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m

    def count_gates(self) -> int:
        """Total number of gate_scores across all prunable layers."""
        return sum(layer.gate_scores.numel() for layer in self.prunable_layers())

    def sparsity_loss(self) -> torch.Tensor:
        """Normalized mean gate value in [0, 1].

        Summing sigmoid(gate_scores) across layers and dividing by total gate
        count gives the *average gate value*. Interpretable regardless of
        network size, so λ values transfer across architectures.
        """
        total_sum = 0.0
        total_count = 0
        for layer in self.prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)
            total_sum = total_sum + gates.sum()
            total_count += gates.numel()
        return total_sum / total_count

    @torch.no_grad()
    def gate_statistics(self, pruning_threshold: float = 1e-2):
        """Per-layer + global stats. Returns a list of dicts + a global dict.
        Only used for logging / diagnostics — does not affect gradients.
        """
        per_layer = []
        total_gates = 0
        total_pruned = 0
        for i, layer in enumerate(self.prunable_layers(), start=1):
            gates = torch.sigmoid(layer.gate_scores)
            n = gates.numel()
            pruned = (gates < pruning_threshold).sum().item()
            per_layer.append({
                "layer": f"fc{i}",
                "shape": tuple(layer.gate_scores.shape),
                "total": n,
                "pruned": pruned,
                "sparsity_pct": 100.0 * pruned / n,
                "mean_gate": gates.mean().item(),
            })
            total_gates += n
            total_pruned += pruned
        global_stats = {
            "total": total_gates,
            "pruned": total_pruned,
            "sparsity_pct": 100.0 * total_pruned / total_gates,
        }
        return per_layer, global_stats


# ---------------------------------------------------------------------------
# Sanity check — builds the model, inspects params, does a forward + backward
# ---------------------------------------------------------------------------
def _model_sanity_check():
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = SelfPruningMLP().to(device)

    # --- Parameter / gate accounting ---
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_gates = model.count_gates()

    print("[model]")
    print(model)
    print()
    print("[params]")
    print(f"  total trainable params : {total_params:,}")
    print(f"  total gates            : {total_gates:,}  "
          f"(plan said ~1,706,000)")
    print()

    # --- Forward pass on a dummy CIFAR-10 batch ---
    x = torch.randn(4, 3, 32, 32, device=device)
    y = torch.randint(0, 10, (4,), device=device)
    logits = model(x)
    print("[forward]")
    print(f"  input  shape : {tuple(x.shape)}")
    print(f"  logits shape : {tuple(logits.shape)}  (expected (4, 10))")
    print()

    # --- Sparsity loss at init (should be ≈ 0.88, since all gates ≈ 0.88) ---
    spar = model.sparsity_loss()
    print("[sparsity loss at init]")
    print(f"  value : {spar.item():.4f}  (expected ≈ 0.88)")
    print()

    # --- Backward: confirm gate_scores in ALL layers receive gradients ---
    cls_loss = F.cross_entropy(logits, y)
    total_loss = cls_loss + 0.1 * spar
    total_loss.backward()

    print("[grad check — every prunable layer must have gate_scores.grad > 0]")
    all_ok = True
    for i, layer in enumerate(model.prunable_layers(), start=1):
        g = layer.gate_scores.grad
        ok = g is not None and g.abs().sum().item() > 0
        all_ok = all_ok and ok
        print(f"  fc{i}.gate_scores.grad : sum={g.abs().sum().item():.6f}  "
              f"{'✓' if ok else '✗'}")
    print()

    # --- Per-layer gate stats at init ---
    per_layer, global_stats = model.gate_statistics()
    print("[gate statistics at init]  (should show ~0% pruned — gates all open)")
    for row in per_layer:
        print(f"  {row['layer']:4s}  shape={str(row['shape']):>15s}  "
              f"total={row['total']:>9,}  pruned={row['pruned']:>6,}  "
              f"sparsity={row['sparsity_pct']:5.2f}%  "
              f"mean_gate={row['mean_gate']:.3f}")
    print(f"  GLOBAL  total={global_stats['total']:,}  "
          f"pruned={global_stats['pruned']:,}  "
          f"sparsity={global_stats['sparsity_pct']:.2f}%")
    print()

    assert all_ok, "gate_scores.grad missing on one or more layers!"
    print(f"[device] {device}")
    print("[ok] Phase 3 complete.")


if __name__ == "__main__":
    _model_sanity_check()