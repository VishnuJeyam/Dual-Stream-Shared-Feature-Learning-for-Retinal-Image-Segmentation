import torch
import cv2
import numpy as np

from config import Config
from models.full_model import DualStreamModel
from utils.augmentations import preprocess_image
from utils.metrics import (
    dice_score, iou_score,
    multiclass_dice, multiclass_iou
)
from utils.visualize import visualize_sample


# =========================
# 🔹 Load Model
# =========================
def load_model(device):
    model = DualStreamModel(
        in_channels=Config.IN_CHANNELS,
        num_classes=Config.NUM_CLASSES
    ).to(device)

    state_dict = torch.load(f"{Config.SAVE_DIR}/{Config.MODEL_NAME}", map_location=device)
    model.load_state_dict(state_dict, strict=False)

    model.eval()
    return model


# =========================
# 🔹 Load Image + Mask (optional)
# =========================
def load_image(image_path, mask_path=None):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("❌ Image not found")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if mask_path:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    else:
        mask = None

    return image, mask


# =========================
# 🔹 Preprocess
# =========================
def prepare_input(image, mask=None):
    if mask is None:
        # dummy mask (only for preprocessing compatibility)
        mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

    image, mask = preprocess_image(image, mask)

    image = np.transpose(image, (2, 0, 1))
    image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)

    mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    return image, mask


# =========================
# 🔹 Inference
# =========================
def infer(image_path, mask_path=None):
    device = Config.DEVICE

    model = load_model(device)

    image, gt_mask = load_image(image_path, mask_path)
    image_tensor, mask_tensor = prepare_input(image, gt_mask)

    image_tensor = image_tensor.to(device)
    mask_tensor = mask_tensor.to(device)

    with torch.no_grad():
        Oseg, Osr = model(image_tensor)

    # =========================
    # 🔹 Metrics (if GT available)
    # =========================
    if mask_path:
        if Config.NUM_CLASSES == 1:
            dice = dice_score(Oseg, mask_tensor)
            iou = iou_score(Oseg, mask_tensor)
        else:
            dice = multiclass_dice(Oseg, mask_tensor.squeeze(1), Config.NUM_CLASSES)
            iou = multiclass_iou(Oseg, mask_tensor.squeeze(1), Config.NUM_CLASSES)

        print(f"🎯 Dice: {dice:.4f}")
        print(f"🎯 IoU : {iou:.4f}")
    else:
        print("⚠️ No ground truth provided → skipping metrics")

    # =========================
    # 🔹 Visualization
    # =========================
    visualize_sample(
        image_tensor[0].cpu(),
        mask_tensor[0].squeeze(0).cpu(),
        Oseg[0].cpu(),
        Osr[0].cpu(),
        save=True,
        save_path="results",
        filename="single_inference.png",
        show=True,
        num_classes=Config.NUM_CLASSES
    )


# =========================
# 🔹 Run
# =========================
if __name__ == "__main__":
    infer(
        image_path="Samples/lesion/ddr1_img.jpg",
        mask_path="Samples/lesion/ddr1_mask.png"  # optional (add if available)
    )