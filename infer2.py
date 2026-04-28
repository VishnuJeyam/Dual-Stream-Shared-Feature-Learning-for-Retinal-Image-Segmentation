import torch
import cv2
import numpy as np
import os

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

    state_dict = torch.load(
        f"{Config.SAVE_DIR}/{Config.MODEL_NAME}",
        map_location=device
    )
    model.load_state_dict(state_dict, strict=False)

    model.eval()
    return model


# =========================
# 🔹 Load Image
# =========================
def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("❌ Image not found")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


# =========================
# 🔹 Load DDR Multi-Class Mask
# =========================
def load_ddr_mask(mask_root, image_path):
    base_name = os.path.splitext(os.path.basename(image_path))[0]

    h = Config.IMG_SIZE
    w = Config.IMG_SIZE

    extensions = [".png", ".jpg", ".jpeg", ".tif", ".tiff"]

    def load_mask(folder):
        for ext in extensions:
            path = os.path.join(mask_root, folder, base_name + ext)
            if os.path.exists(path):
                mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return np.zeros((h, w), dtype=np.uint8)

    # Load each lesion mask
    mask_ma = load_mask("MA")
    mask_he = load_mask("HE")
    mask_ex = load_mask("EX")
    mask_se = load_mask("SE")

    # Combine into multi-class mask
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[mask_ma > 0] = 1
    mask[mask_he > 0] = 2
    mask[mask_ex > 0] = 3
    mask[mask_se > 0] = 4

    return mask


# =========================
# 🔹 Preprocess Input
# =========================
def prepare_input(image, mask=None):
    if mask is None:
        mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

    image, mask = preprocess_image(image, mask)

    # Image → tensor
    image = np.transpose(image, (2, 0, 1))
    image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)

    # Mask → tensor
    mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    return image, mask


# =========================
# 🔹 Inference
# =========================
def infer(image_path, mask_input=None):
    device = Config.DEVICE

    # Load model
    model = load_model(device)

    # Load image
    image = load_image(image_path)

    # =========================
    # 🔹 Load Ground Truth Mask
    # =========================
    gt_mask = None

    if mask_input:
        if Config.NUM_CLASSES == 1:
            # FIVES → direct mask
            gt_mask = cv2.imread(mask_input, cv2.IMREAD_GRAYSCALE)
        else:
            # DDR → folder containing MA, HE, EX, SE
            gt_mask = load_ddr_mask(mask_input, image_path)

    # Prepare input
    image_tensor, mask_tensor = prepare_input(image, gt_mask)

    image_tensor = image_tensor.to(device)
    mask_tensor = mask_tensor.to(device)

    # =========================
    # 🔹 Forward
    # =========================
    with torch.no_grad():
        Oseg, Osr = model(image_tensor)

    # =========================
    # 🔹 Metrics
    # =========================
    if gt_mask is not None:
        if Config.NUM_CLASSES == 1:
            dice = dice_score(Oseg, mask_tensor)
            iou = iou_score(Oseg, mask_tensor)
        else:
            dice = multiclass_dice(
                Oseg,
                mask_tensor.squeeze(1),
                Config.NUM_CLASSES
            )
            iou = multiclass_iou(
                Oseg,
                mask_tensor.squeeze(1),
                Config.NUM_CLASSES
            )

        print(f"🎯 Dice: {dice:.4f}")
        print(f"🎯 IoU : {iou:.4f}")
    else:
        print("⚠️ No ground truth provided → skipping metrics")

    # =========================
    # 🔹 Visualization
    # =========================
    visualize_sample(
        image_tensor[0].cpu(),
        mask_tensor[0].squeeze(0).cpu(),   # 🔥 FIXED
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

    # 🔵 DDR Example
    infer(
        image_path="Samples/lesion/ddr1_img.jpg",
        mask_input="Samples/lesion/masks"   # folder with MA, HE, EX, SE
    )

    # 🟢 FIVES Example
    # infer(
    #     image_path="Samples/vessel/img.png",
    #     mask_input="Samples/vessel/mask.png"
    # )