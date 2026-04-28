# models/encoder.py

import torch
import torch.nn as nn


# =========================
# 🔹 Basic Conv Block
# =========================
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


# =========================
# 🔹 Encoder
# =========================
class Encoder(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()

        # Downsampling layers
        self.enc1 = ConvBlock(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)

        self.enc3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        self.enc4 = ConvBlock(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)

    def forward(self, x):
        # Encoder stages
        x1 = self.enc1(x)   # [B, 64, H, W]
        p1 = self.pool1(x1)

        x2 = self.enc2(p1)  # [B, 128, H/2, W/2]
        p2 = self.pool2(x2)

        x3 = self.enc3(p2)  # [B, 256, H/4, W/4]
        p3 = self.pool3(x3)

        x4 = self.enc4(p3)  # [B, 512, H/8, W/8]
        p4 = self.pool4(x4)

        # Bottleneck
        bottleneck = self.bottleneck(p4)  # [B, 1024, H/16, W/16]

        return bottleneck, [x1, x2, x3, x4]