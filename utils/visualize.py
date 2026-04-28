# utils/visualize.py

import matplotlib.pyplot as plt
import torch
import numpy as np
import os
from IPython.display import display
from matplotlib.colors import ListedColormap


def denormalize(img):
    img = img - img.min()
    img = img / (img.max() + 1e-8)
    return img


def visualize_sample(image, gt_mask, pred_mask, sr_image=None,
                     save=True, save_path="results", filename="sample.png",
                     show=True, num_classes=1):

    # =========================
    # Convert tensors → numpy
    # =========================
    image = image.detach().cpu().permute(1, 2, 0).numpy()
    gt_mask = gt_mask.detach().cpu().numpy()

    # =========================
    # 🔥 HANDLE PREDICTION (KEY FIX)
    # =========================
    if num_classes == 1:
        # Binary (FIVES)
        pred_mask = torch.sigmoid(pred_mask)
        pred_mask = (pred_mask > 0.5).float()
        pred_mask = pred_mask.detach().cpu().squeeze().numpy()

        gt_mask = gt_mask.squeeze()

        cmap = "gray"

    else:
        # 🔥 Multi-class (DDR)
        pred_mask = torch.argmax(pred_mask, dim=0).cpu().numpy()
        gt_mask = gt_mask.astype(np.int64)

        # Define colors: [Background, MA, SE, EX, HE]
        colors = [
          (0, 0, 0),        # 0 → Black (background)
          (1, 0, 0),        # 1 → Red (MA)
          (0, 1, 0),        # 2 → Green (SE)
          (0, 0, 1),        # 3 → Blue (EX)
          (1, 1, 0),        # 4 → Yellow (HE)
          ]
        cmap = ListedColormap(colors)

    # =========================
    # SR Image
    # =========================
    if sr_image is not None:
        sr_image = sr_image.detach().cpu().permute(1, 2, 0).numpy()
        sr_image = denormalize(sr_image)

    # =========================
    # Normalize input image
    # =========================
    image = denormalize(image)

    # =========================
    # Create figure
    # =========================
    fig, axes = plt.subplots(1, 4 if sr_image is not None else 3, figsize=(12, 4))

    axes[0].imshow(image)
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(gt_mask, cmap=cmap)
    axes[1].set_title("GT")
    axes[1].axis("off")

    axes[2].imshow(pred_mask, cmap=cmap)
    axes[2].set_title("Pred")
    axes[2].axis("off")

    if sr_image is not None:
        axes[3].imshow(sr_image)
        axes[3].set_title("SR")
        axes[3].axis("off")

    plt.tight_layout()

    # =========================
    # 🔥 SAVE IMAGE
    # =========================
    if save:
        os.makedirs(save_path, exist_ok=True)
        full_path = os.path.join(save_path, filename)
        plt.savefig(full_path, bbox_inches="tight")
        print(f"✅ Saved: {full_path}")

    # =========================
    # Display
    # =========================
    if show:
        display(fig)

    plt.close(fig)