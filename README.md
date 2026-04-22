# Self-Pruning Neural Network

A PyTorch implementation of a neural network that learns which of its own
connections to remove during training via differentiable gates.

## Architecture
- 3-layer MLP on CIFAR-10
- Every `nn.Linear` replaced with `PrunableLinear`: each weight has a
  learnable gate score, and `gates = sigmoid(gate_scores)` multiply weights
  during forward pass.
- Trained jointly with classification loss + λ × normalized sparsity loss.

## Setup
\`\`\`bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install torch torchvision matplotlib --index-url https://download.pytorch.org/whl/cu118
\`\`\`

## Run
\`\`\`bash
python phase1_setup.py          # verify data pipeline
python phase2_prunable_layer.py # verify gate gradient flow
python phase3_model.py          # verify full model
python phase4_losses.py         # verify loss + lambda schedule
python phase5_train.py --lam 20 --epochs 15   # train
\`\`\`

## Files
- `phase1_setup.py` — CIFAR-10 loading, 45k/5k/10k splits, device setup
- `phase2_prunable_layer.py` — `PrunableLinear` layer with gradient sanity check
- `phase3_model.py` — `SelfPruningMLP` (3 stacked PrunableLinear layers)
- `phase4_losses.py` — classification + normalized sparsity loss, λ warmup schedule
- `phase5_train.py` — full training loop with per-epoch logging