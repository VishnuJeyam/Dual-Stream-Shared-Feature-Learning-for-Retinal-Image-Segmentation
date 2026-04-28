# models/decoder.py

import torch
import torch.nn as nn


# =========================
# 🔹 Up Convolution Block
# =========================
class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

        self.conv = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# =========================
# 🔹 Residual Block (NEW 🔥)
# =========================
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels)
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


# =========================
# 🔹 Segmentation Decoder
# =========================
class SegDecoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.up4 = UpBlock(1024, 512)
        self.up3 = UpBlock(512, 256)
        self.up2 = UpBlock(256, 128)
        self.up1 = UpBlock(128, 64)

    def forward(self, bottleneck, skips):
        x1, x2, x3, x4 = skips

        x = self.up4(bottleneck, x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)

        return x


# =========================
# 🔹 Enhanced SR Decoder 🔥
# =========================
class SRDecoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.up4 = UpBlock(1024, 512)
        self.up3 = UpBlock(512, 256)
        self.up2 = UpBlock(256, 128)
        self.up1 = UpBlock(128, 64)

        # 🔥 NEW: Residual refinement
        self.res_blocks = nn.Sequential(
            ResidualBlock(64),
            ResidualBlock(64),
            ResidualBlock(64),
        )

        # 🔥 NEW: Multi-scale feature extraction
        self.multi_scale = nn.ModuleList([
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.Conv2d(64, 64, kernel_size=3, padding=2, dilation=2),
            nn.Conv2d(64, 64, kernel_size=3, padding=3, dilation=3),
        ])

        # 🔥 Fuse multi-scale
        self.fuse = nn.Conv2d(64 * 3, 64, kernel_size=1)

        # 🔥 Final output
        self.final_conv = nn.Conv2d(64, 3, kernel_size=1)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, bottleneck, skips):
        x1, x2, x3, x4 = skips

        x = self.up4(bottleneck, x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)

        # 🔥 Residual enhancement
        x = self.res_blocks(x)

        # 🔥 Multi-scale features
        ms_features = []
        for conv in self.multi_scale:
            ms_features.append(conv(x))

        x = torch.cat(ms_features, dim=1)
        x = self.relu(self.fuse(x))

        return x  # return feature map (not RGB yet)