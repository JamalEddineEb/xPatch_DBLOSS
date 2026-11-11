import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

from ts_benchmark.baselines.xPatch.layers.decomp import DECOMP
from ts_benchmark.baselines.xPatch.layers.revin import RevIN
from ts_benchmark.baselines.xPatch.layers.network import Network
from ts_benchmark.baselines.utils import ArctanLoss

# Check device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running 3-Heads Gradient Diagnosis on {device}")

# Synthetic data mimicking ETTh2 batch [Batch=32, L=96, C=7]
B, L, H, C = 32, 96, 96, 7
revin = RevIN(C, affine=True).to(device)
decomp = DECOMP("ema", 0.08, 0.5).to(device)
net = Network(L, H, 16, 8, "end").to(device)
criterion_primary = ArctanLoss(H).to(device)

optimizer = torch.optim.Adam(list(net.parameters()) + list(revin.parameters()), lr=1e-4)

# Create synthetic diurnal series
t = torch.linspace(0, 10, L + H).unsqueeze(0).unsqueeze(-1).repeat(B, 1, C).to(device)
series = 20.0 + 3.0 * torch.sin(2 * math.pi * t) + 0.5 * t + torch.randn_like(t) * 0.2

x_raw = series[:, :L, :]
y_raw = series[:, -H:, :]

cosine_sims = []
grad_ratios = []

for step in range(50):
    optimizer.zero_grad()
    
    # 1. Forward
    x_norm = revin(x_raw, "norm")
    s_init, t_init = decomp(x_norm)
    x_pred_norm, s_out, t_out = net(s_init, t_init)
    x_pred = revin(x_pred_norm, "denorm")
    
    # 2. Decompose continuous target
    full_norm = revin._normalize(series)
    target_s, target_t = decomp(full_norm)
    target_s = target_s[:, -H:, :]
    target_t = target_t[:, -H:, :]
    
    # Primary loss
    l_primary = criterion_primary(x_pred, y_raw)
    
    # Auxiliary loss (on seasonal head)
    i = torch.arange(1, H + 1, dtype=torch.float32, device=device)
    r = (-torch.atan(i) + math.pi / 4 + 1).view(1, -1, 1)
    l_aux = (r * (s_out - target_s).abs()).mean()
    
    # Compute gradients of CNN parameters with respect to l_primary
    cnn_params = (list(net.fc1.parameters()) + list(net.conv1.parameters()) + 
                  list(net.fc2.parameters()) + list(net.conv2.parameters()) + 
                  list(net.fc3.parameters()) + list(net.fc4.parameters()))
    
    grads_primary = torch.autograd.grad(l_primary, cnn_params, retain_graph=True, allow_unused=True)
    grads_aux = torch.autograd.grad(l_aux, cnn_params, retain_graph=True, allow_unused=True)
    
    vec_p = torch.cat([g.reshape(-1) for g in grads_primary if g is not None])
    vec_a = torch.cat([g.reshape(-1) for g in grads_aux if g is not None])
    
    cos = (torch.dot(vec_p, vec_a) / (vec_p.norm() * vec_a.norm() + 1e-8)).item()
    ratio = (vec_a.norm() / (vec_p.norm() + 1e-8)).item()
    
    cosine_sims.append(cos)
    grad_ratios.append(ratio)
    
    # Update
    total_loss = l_primary + 0.05 * l_aux
    total_loss.backward()
    optimizer.step()

print(f"\n=== Gradient Alignment Diagnosis over 50 steps ===")
print(f"Mean Cosine Similarity between Primary & Seasonal Head: {np.mean(cosine_sims):.4f}")
print(f"Min Cosine Similarity:  {np.min(cosine_sims):.4f}")
print(f"Max Cosine Similarity:  {np.max(cosine_sims):.4f}")
print(f"Fraction of steps with Negative Gradient Conflict (cos < 0): {(np.array(cosine_sims) < 0).mean()*100:.1f}%")
print(f"Norm Ratio ||grad_aux|| / ||grad_primary||: {np.mean(grad_ratios):.2f}x")
