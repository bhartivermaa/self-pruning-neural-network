"""
Phase 2: PrunableLinear Layer
-----------------------------
A drop-in replacement for nn.Linear where every weight has a learnable
gate_score. During forward, gates = sigmoid(gate_scores) ∈ (0, 1) multiply
the weight matrix element-wise. Gates are trained jointly with weights via
normal backprop — no special tricks, no detaches, no straight-through
estimators. The sparsity loss (Phase 4) is what pushes gates toward 0.

Key design decisions (from the action plan):
- gate_scores initialized to 2.0 → sigmoid(2.0) ≈ 0.88, so the layer
  behaves close to a normal Linear at init (network learns to CLOSE gates).
- bias is NOT gated — spec only gates weights.
- weight uses Kaiming uniform init (matches nn.Linear default).

A gradient sanity check at the bottom confirms gate_scores.grad flows.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        # Standard linear parameters
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Gate scores: one per weight. sigmoid(2.0) ≈ 0.88 at init.
        self.gate_scores = nn.Parameter(
            torch.full((out_features, in_features), 2.0)
        )

        self.reset_parameters()

    def reset_parameters(self):
        # Kaiming uniform — same as nn.Linear default
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.bias)
        # gate_scores stay at their constant 2.0 init

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ---------------------------------------------------------------------------
# Gradient sanity check
# ---------------------------------------------------------------------------
def _gradient_sanity_check():
    """One forward + backward pass on dummy data.
    Confirms weight.grad, bias.grad, AND gate_scores.grad all flow properly.
    """
    torch.manual_seed(0)
    layer = PrunableLinear(in_features=8, out_features=4)

    x = torch.randn(16, 8)           # batch of 16, 8 features
    target = torch.randn(16, 4)      # dummy regression target

    y = layer(x)
    loss = F.mse_loss(y, target)
    loss.backward()

    # --- Assertions ---
    assert layer.weight.grad is not None, "weight.grad is None"
    assert layer.bias.grad is not None, "bias.grad is None"
    assert layer.gate_scores.grad is not None, \
        "gate_scores.grad is None — gradients aren't flowing into gates!"

    w_grad = layer.weight.grad.abs().sum().item()
    b_grad = layer.bias.grad.abs().sum().item()
    g_grad = layer.gate_scores.grad.abs().sum().item()

    assert w_grad > 0, f"weight gradient sum is 0 (got {w_grad})"
    assert b_grad > 0, f"bias gradient sum is 0 (got {b_grad})"
    assert g_grad > 0, f"gate_scores gradient sum is 0 (got {g_grad})"

    # --- Report ---
    print("[layer]")
    print(f"  {layer}")
    print(f"  weight params      : {layer.weight.numel()}")
    print(f"  gate_scores params : {layer.gate_scores.numel()}")
    print(f"  init sigmoid(gate) : {torch.sigmoid(layer.gate_scores).mean():.4f}  "
          f"(expected ~0.88)")
    print()
    print("[forward]")
    print(f"  input  shape : {tuple(x.shape)}")
    print(f"  output shape : {tuple(y.shape)}")
    print(f"  loss         : {loss.item():.6f}")
    print()
    print("[grad sanity check]")
    print(f"  |weight.grad|.sum       : {w_grad:.6f}  (>0  ✓)")
    print(f"  |bias.grad|.sum         : {b_grad:.6f}  (>0  ✓)")
    print(f"  |gate_scores.grad|.sum  : {g_grad:.6f}  (>0  ✓)")
    print()
    print("[ok] Phase 2 complete. Gradients flow through gates.")


if __name__ == "__main__":
    _gradient_sanity_check()