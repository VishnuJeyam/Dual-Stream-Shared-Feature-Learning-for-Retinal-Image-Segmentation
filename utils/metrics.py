# utils/metrics.py
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

import warnings
warnings.filterwarnings("ignore")
# =========================
# 🔹 Dice Score (Binary)
# =========================
def dice_score(preds, targets, threshold=0.3, smooth=1e-6):
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()

    preds = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()
    dice = (2. * intersection + smooth) / (
        preds.sum() + targets.sum() + smooth
    )

    return dice.item()


# =========================
# 🔹 IoU Score (Binary)
# =========================
def iou_score(preds, targets, threshold=0.3, smooth=1e-6):
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()

    preds = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum() - intersection

    iou = (intersection + smooth) / (union + smooth)

    return iou.item()


# =========================
# 🔹 MCC (Matthews Correlation Coefficient)
# =========================
def mcc_score(preds, targets, threshold=0.3):
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()

    preds = preds.view(-1)
    targets = targets.view(-1)

    TP = ((preds == 1) & (targets == 1)).sum().float()
    TN = ((preds == 0) & (targets == 0)).sum().float()
    FP = ((preds == 1) & (targets == 0)).sum().float()
    FN = ((preds == 0) & (targets == 1)).sum().float()

    numerator = (TP * TN - FP * FN)
    denominator = torch.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN) + 1e-6)

    return (numerator / denominator).item()


# =========================
# 🔹 BM (Balanced Measure)
# =========================
def bm_score(preds, targets, threshold=0.3):
    preds = torch.sigmoid(preds)
    preds = (preds > threshold).float()

    preds = preds.view(-1)
    targets = targets.view(-1)

    TP = ((preds == 1) & (targets == 1)).sum().float()
    TN = ((preds == 0) & (targets == 0)).sum().float()
    FP = ((preds == 1) & (targets == 0)).sum().float()
    FN = ((preds == 0) & (targets == 1)).sum().float()

    sensitivity = TP / (TP + FN + 1e-6)
    specificity = TN / (TN + FP + 1e-6)

    return (sensitivity + specificity) / 2


# =========================
# 🔹 Multi-class Dice (mDice)
# =========================
def multiclass_dice(preds, targets, num_classes, smooth=1e-6):
    preds = torch.argmax(preds, dim=1)

    dice_total = 0.0
    count = 0

    for cls in range(1, num_classes):
        pred_cls = (preds == cls).float()
        target_cls = (targets == cls).float()

        if target_cls.sum() == 0:
            continue

        intersection = (pred_cls * target_cls).sum()
        dice = (2 * intersection + smooth) / (
            pred_cls.sum() + target_cls.sum() + smooth
        )

        dice_total += dice
        count += 1

    return (dice_total / count).item() if count > 0 else 0.0


# =========================
# 🔹 Multi-class IoU (mIoU)
# =========================
def multiclass_iou(preds, targets, num_classes, smooth=1e-6):
    preds = torch.argmax(preds, dim=1)

    iou_total = 0.0
    count = 0

    for cls in range(1, num_classes):
        pred_cls = (preds == cls).float()
        target_cls = (targets == cls).float()

        if target_cls.sum() == 0:
            continue

        intersection = (pred_cls * target_cls).sum()
        union = pred_cls.sum() + target_cls.sum() - intersection

        iou = (intersection + smooth) / (union + smooth)

        iou_total += iou
        count += 1

    return (iou_total / count).item() if count > 0 else 0.0


# =========================
# 🔹 mAUC (IMPORTANT 🔥)
# =========================
def multiclass_auc(preds, targets, num_classes):
    preds = F.softmax(preds, dim=1)
    preds = preds.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()

    aucs = []

    for cls in range(1, num_classes):
        gt = (targets == cls).astype(int).flatten()
        pr = preds[:, cls].flatten()

        # 🔥 FIX: skip if only one class present
        if len(np.unique(gt)) < 2:
            continue

        try:
            auc = roc_auc_score(gt, pr)
            aucs.append(auc)
        except:
            continue

    return sum(aucs) / len(aucs) if len(aucs) > 0 else 0.0