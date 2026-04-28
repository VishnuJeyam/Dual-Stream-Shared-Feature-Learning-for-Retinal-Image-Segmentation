# models/cbam.py

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# 🔹 Channel Attention
# =========================
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels, bias=False)
        )

    def forward(self, x):
        b, c, h, w = x.size()

        # Global Average Pooling
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)

        # Global Max Pooling
        max_pool = F.adaptive_max_pool2d(x, 1).view(b, c)

        # Shared MLP
        avg_out = self.mlp(avg_pool)
        max_out = self.mlp(max_pool)

        # Combine + Sigmoid
        scale = torch.sigmoid(avg_out + max_out).view(b, c, 1, 1)

        return x * scale


# =========================
# 🔹 Spatial Attention
# =========================
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()

        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        # Channel-wise average
        avg_out = torch.mean(x, dim=1, keepdim=True)

        # Channel-wise max
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # Concatenate
        x_cat = torch.cat([avg_out, max_out], dim=1)

        # Spatial attention map
        scale = torch.sigmoid(self.conv(x_cat))

        return x * scale


# =========================
# 🔹 CBAM Module
# =========================
class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()

        self.channel_att = ChannelAttention(in_channels, reduction)
        self.spatial_att = SpatialAttention()

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x