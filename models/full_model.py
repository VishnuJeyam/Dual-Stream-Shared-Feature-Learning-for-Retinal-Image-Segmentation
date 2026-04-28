# models/full_model.py

import torch
import torch.nn as nn

from models.encoder import Encoder
from models.decoder import SegDecoder, SRDecoder
from models.mscg import MSCG_CBAM


class DualStreamModel(nn.Module):
    def __init__(self, in_channels=3, num_classes=1):
        super().__init__()

        # =========================
        # 🔹 Shared Encoder
        # =========================
        self.encoder = Encoder(in_channels)

        # =========================
        # 🔹 Dual Decoders
        # =========================
        self.seg_decoder = SegDecoder()
        self.sr_decoder = SRDecoder()

        # =========================
        # 🔹 Shared Feature Module (MSCG)
        # =========================
        self.mscg = MSCG_CBAM(in_channels=64)  # last decoder feature size

        # =========================
        # 🔹 Task Heads
        # =========================
        self.seg_head = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, num_classes, 1)
            )
        self.sr_head = nn.Conv2d(64, 3, kernel_size=1)  # SR already outputs RGB

    def forward(self, x):
        # =========================
        # 1. Encoder
        # =========================
        bottleneck, skips = self.encoder(x)

        # =========================
        # 2. Dual Decoding
        # =========================
        Fseg = self.seg_decoder(bottleneck, skips)
        Fsr = self.sr_decoder(bottleneck, skips)
        # MSCG
        Fseg, Fsr = self.mscg(Fseg, Fsr)
        # Heads
        Oseg = self.seg_head(Fseg)
        # SR head (convert to RGB AFTER MSCG)
        Osr = self.sr_head(Fsr)

        return Oseg, Osr