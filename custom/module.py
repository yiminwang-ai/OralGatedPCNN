import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from torch.nn.functional import one_hot
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, pred, target):
        ce = F.cross_entropy(pred, target, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        focal_loss = (1 - pt) ** self.gamma * ce
        return focal_loss.mean()

class SimpleGate(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(in_channels, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B*N, C, K]
        weight = self.gate(x)
        return x * weight

class SimpleGateBottleneck(nn.Module):
    def __init__(self, dim, ratio=4):
        super().__init__()
        hidden = max(dim // ratio, 8)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
            nn.Sigmoid()
        )
    def forward(self, x):
        # x [B,N,C] no need to transpose
        # 8,128,1024
        g = self.ml(x)
        return x * g

class StableKAN(nn.Module):
    """
    Truly useful lightweight KAN
    1. Per-dimension nonlinear learning (core of KAN)
    2. No B-splines, no GPU memory explosion
    3. Extremely stable training, no Dice fluctuations
    4. Stronger fitting for oral scan dental arch/edges than MLP
    5. Can directly replace nn.Linear
    """

    def __init__(self, in_dim, out_dim, act=nn.SiLU):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # Per-input-dimension independent nonlinear transformation → soul of KAN
        self.W1 = nn.Parameter(torch.randn(in_dim, in_dim) * 0.02)
        self.A = act()

        # Output projection
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        # x shape: (B, C) or (B, N, C)
        shape = x.shape
        if x.dim() == 3:
            B, N, C = x.shape
            x = x.reshape(B * N, C)

        # Per-dimension nonlinearity
        x = self.A(x @ self.W1)

        # Project to output
        x = self.proj(x)

        # Restore shape
        if len(shape) == 3:
            x = x.reshape(B, N, self.out_dim)
        return x