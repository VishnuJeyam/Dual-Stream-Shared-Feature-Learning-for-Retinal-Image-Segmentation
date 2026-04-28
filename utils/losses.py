# utils/losses.py

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# 🔹 Dice Loss (Binary)
# =========================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        preds = torch.sigmoid(preds)

        batch_size = preds.shape[0]
        dice = 0.0

        for i in range(batch_size):
            p = preds[i].view(-1)
            t = targets[i].view(-1)

            intersection = (p * t).sum()
            dice += (2. * intersection + self.smooth) / (
                p.sum() + t.sum() + self.smooth
            )

        return 1 - (dice / batch_size)


# =========================
# 🔹 Focal Loss (Binary only)
# =========================
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, preds, targets):
        bce = F.binary_cross_entropy_with_logits(preds, targets, reduction='none')
        pt = torch.exp(-bce)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


# =========================
# 🔹 Boundary Loss (Binary only)
# =========================
class BoundaryLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, preds, targets):
        preds = torch.sigmoid(preds)
        return torch.mean(torch.abs(preds - targets))


# =========================
# 🔹 Multi-class Dice Loss (FIXED 🔥)
# =========================
class MultiClassDiceLoss(nn.Module):
    def __init__(self, num_classes=5, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, preds, targets):
        preds = F.softmax(preds, dim=1)

        targets_onehot = F.one_hot(targets, num_classes=self.num_classes)
        targets_onehot = targets_onehot.permute(0, 3, 1, 2).float()

        dice_total = 0.0

        # 🔥 Skip background (class 0)
        for c in range(1, self.num_classes):
            pred_c = preds[:, c]
            target_c = targets_onehot[:, c]

            intersection = (pred_c * target_c).sum()
            dice = (2 * intersection + self.smooth) / (
                pred_c.sum() + target_c.sum() + self.smooth
            )

            dice_total += (1 - dice)

        return dice_total / (self.num_classes - 1)


# =========================
# 🔹 Segmentation Loss (FINAL FIX 🔥)
# =========================
class SegmentationLoss(nn.Module):
    def __init__(self, num_classes=1):
        super().__init__()

        self.num_classes = num_classes

        if num_classes == 1:
            # ✅ Binary (Vessel)
            self.focal = FocalLoss()
            self.dice = DiceLoss()
            self.boundary = BoundaryLoss()

        else:
            # ✅ Multi-class (Lesion) → SIMPLE & STABLE
            weights = torch.tensor([0.2, 3.0, 2.0, 2.0, 2.5])
            self.ce = nn.CrossEntropyLoss(weight=weights)
            self.dice = MultiClassDiceLoss(num_classes)

    def forward(self, preds, targets):
        if self.num_classes == 1:
            focal_loss = self.focal(preds, targets)
            dice_loss = self.dice(preds, targets)
            boundary_loss = self.boundary(preds, targets)

            return focal_loss + dice_loss + 0.5 * boundary_loss

        else:
            self.ce.weight = self.ce.weight.to(preds.device)

            ce_loss = self.ce(preds, targets.long())
            dice_loss = self.dice(preds, targets.long())

            # 🔥 NO focal, NO boundary here
            return ce_loss + dice_loss


# =========================
# 🔹 Super-Resolution Loss
# =========================
class SRLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, preds, targets):
        return self.mse(preds, targets)


# =========================
# 🔹 Combined Loss
# =========================
class CombinedLoss(nn.Module):
    def __init__(self, num_classes=1, alpha=1.0, beta=0.001):
        super().__init__()

        self.seg_loss = SegmentationLoss(num_classes)
        self.sr_loss = SRLoss()

        self.alpha = alpha
        self.beta = beta

    def forward(self, Oseg, Osr, seg_gt, sr_gt):
        loss_seg = self.seg_loss(Oseg, seg_gt)
        loss_sr = self.sr_loss(Osr, sr_gt)

        total_loss = self.alpha * loss_seg + self.beta * loss_sr

        return total_loss, loss_seg, loss_sr