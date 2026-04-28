# models/mscg.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.cbam import CBAM
from config import Config

class MSCG_CBAM(nn.Module):
    def __init__(self, in_channels):
        super().__init__()

        # =========================
        # 🔹 Feature Fusion
        # =========================
        self.fuse = nn.Conv2d(in_channels * 2, in_channels, kernel_size=1)

        # =========================
        # 🔹 CBAM Attention
        # =========================
        self.cbam = CBAM(in_channels)

        # =========================
        # 🔹 Multi-Scale (Dilated Convs)
        # =========================
        self.conv_d1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, dilation=1)
        self.conv_d2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=2, dilation=2)
        self.conv_d3 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=3, dilation=3)

        self.bn = nn.BatchNorm2d(in_channels * 3)
        self.relu = nn.ReLU(inplace=True)

        self.merge = nn.Conv2d(in_channels * 3, in_channels, kernel_size=1)

        # =========================
        # 🔹 Cross-Gate (Attention Weights)
        # =========================
        self.seg_gate = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.sr_gate  = nn.Conv2d(in_channels, in_channels, kernel_size=1)

    def forward(self, Fseg, Fsr):
        # =========================
        # 1. Feature Fusion
        # =========================
        F = torch.cat([Fseg, Fsr], dim=1)   # [B, 2C, H, W]
        F = self.fuse(F)                   # [B, C, H, W]

        # =========================
        # 2. CBAM Attention
        # =========================
        F = self.cbam(F)

        # =========================
        # 3. Multi-Scale Features
        # =========================
        f1 = self.conv_d1(F)   # small receptive field
        f2 = self.conv_d2(F)   # medium
        f3 = self.conv_d3(F)   # large

        Fms = torch.cat([f1, f2, f3], dim=1)
        Fms = self.relu(self.bn(Fms))
        Fms = self.merge(Fms)

        # =========================
        # 4. Generate Attention Weights
        # =========================
        Aseg = torch.sigmoid(self.seg_gate(Fms))
        Asr  = torch.sigmoid(self.sr_gate(Fms))

        # =========================
        # 5. Cross-Gating Refinement
        # =========================
        Fseg_out = Fseg + 0.5 * (Aseg * Fseg)
        Fsr_out  = Fsr  + 0.3 * (Asr  * Fsr)

        return Fseg_out, Fsr_out