import torch
from phase3_model import SelfPruningMLP

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SelfPruningMLP().to(device)
ckpt = torch.load("runs/lam_1e-01/model.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])

print(f"{'layer':<5} {'min':>7} {'max':>7} {'mean':>7} {'<0.5':>7} {'<0.1':>7} {'<0.01':>7}")
for i, layer in enumerate(model.prunable_layers(), start=1):
    g = torch.sigmoid(layer.gate_scores)
    n = g.numel()
    print(f"fc{i:<4} "
          f"{g.min().item():>7.4f} "
          f"{g.max().item():>7.4f} "
          f"{g.mean().item():>7.4f} "
          f"{100*(g<0.5).sum().item()/n:>6.2f}% "
          f"{100*(g<0.1).sum().item()/n:>6.2f}% "
          f"{100*(g<0.01).sum().item()/n:>6.2f}%")