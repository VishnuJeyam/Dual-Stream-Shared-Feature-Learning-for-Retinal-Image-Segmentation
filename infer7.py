import streamlit as st
import torch
import cv2
import numpy as np
import os
from PIL import Image

from config import Config
from models.full_model import DualStreamModel
from utils.augmentations import preprocess_image
from utils.metrics import (
    multiclass_dice, multiclass_iou,
    dice_score, iou_score
)

def colorize_mask(mask):
    """
    Convert class mask → colored RGB image
    """

    h, w = mask.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)

    # 🔥 Define colors for each class
    colors = {
        0: [0, 0, 0],        # Background → Black
        1: [255, 0, 0],      # MA → Red
        2: [0, 255, 0],      # HE → Green
        3: [0, 0, 255],      # EX → Blue
        4: [255, 255, 0],    # SE → Yellow
    }

    for cls, color in colors.items():
        colored[mask == cls] = color

    return colored

# =========================
# 🔹 Load DDR Mask
# =========================
def load_ddr_mask(mask_root, image_name):
    base_name = os.path.splitext(image_name)[0]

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

    mask_ma = load_mask("MA")
    mask_he = load_mask("HE")
    mask_ex = load_mask("EX")
    mask_se = load_mask("SE")

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[mask_ma > 0] = 1
    mask[mask_he > 0] = 2
    mask[mask_ex > 0] = 3
    mask[mask_se > 0] = 4

    return mask


# =========================
# 🔹 Preprocess
# =========================
def prepare_input(image, mask=None):
    if mask is None:
        mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

    image, mask = preprocess_image(image, mask)

    image = np.transpose(image, (2, 0, 1))
    image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)

    mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    return image, mask


# =========================
# 🔹 MAIN UI
# =========================
def main():
    st.set_page_config(page_title="Retinal Segmentation", layout="wide")
    st.title("👁️ Retinal Image Segmentation")

    # =========================
    # 🔹 Sidebar Config
    # =========================
    st.sidebar.header("⚙️ Configuration")

    dataset = st.sidebar.selectbox(
        "Select Dataset",
        ["FIVES", "DDR", "IDRID"]
    )

    model_name = st.sidebar.text_input(
        "Model File (.pth)",
        value=Config.MODEL_NAME
    )

    # Dynamic class setting
    if dataset == "FIVES":
        num_classes = 1
    else:
        num_classes = 5

    st.sidebar.write(f"Classes: {num_classes}")

    # =========================
    # 🔹 Inputs
    # =========================
    uploaded_img = st.file_uploader("Upload Retinal Image", type=["jpg", "jpeg", "png"])
    mask_input = st.text_input("Mask Path / Folder (Optional)")

    if uploaded_img is not None:

        image = np.array(Image.open(uploaded_img).convert("RGB"))

        device = torch.device(Config.DEVICE)

        # =========================
        # 🔥 IMPORTANT FIX
        # =========================
        Config.NUM_CLASSES = num_classes   # 🔥 sync config

        # =========================
        # 🔹 Load Model
        # =========================
        model = DualStreamModel(
            in_channels=Config.IN_CHANNELS,
            num_classes=num_classes
        ).to(device)

        try:
            state_dict = torch.load(
                f"{Config.SAVE_DIR}/{model_name}",
                map_location=device
            )
            model.load_state_dict(state_dict, strict=False)
            model.eval()
        except:
            st.error("❌ Model loading failed.")
            return

        # =========================
        # 🔹 Load GT Mask
        # =========================
        gt_mask = None

        if mask_input:
            if dataset == "FIVES":
                if os.path.exists(mask_input):
                    gt_mask = cv2.imread(mask_input, cv2.IMREAD_GRAYSCALE)

                    # 🔥 FIX: normalize mask
                    gt_mask = (gt_mask > 0).astype(np.uint8)

                else:
                    st.warning("⚠️ Invalid mask path")

            else:
                if os.path.exists(mask_input):
                    gt_mask = load_ddr_mask(mask_input, uploaded_img.name)
                else:
                    st.warning("⚠️ Invalid mask folder")

        # =========================
        # 🔹 Prepare Input
        # =========================
        image_tensor, mask_tensor = prepare_input(image, gt_mask)

        image_tensor = image_tensor.to(device)
        mask_tensor = mask_tensor.to(device)

        # =========================
        # 🔹 Inference
        # =========================
        with st.spinner("Analyzing retina..."):
            with torch.no_grad():
                Oseg, Osr = model(image_tensor)

        # =========================
        # 🔹 Prediction
        # =========================
        if num_classes == 1:
            pred_mask = (torch.sigmoid(Oseg) > 0.5).float().cpu().numpy()[0][0]
        else:
            pred_mask = torch.softmax(Oseg, dim=1).argmax(dim=1).cpu().numpy()[0]

        st.write("Predicted classes:", np.unique(pred_mask))

        # =========================
        # 🔹 Metrics
        # =========================
        if gt_mask is not None:
            if num_classes == 1:
                dice = dice_score(Oseg, mask_tensor)
                iou = iou_score(Oseg, mask_tensor)
            else:
                dice = multiclass_dice(
                    Oseg,
                    mask_tensor.squeeze(1),
                    num_classes
                )
                iou = multiclass_iou(
                    Oseg,
                    mask_tensor.squeeze(1),
                    num_classes
                )

            m1, m2 = st.columns(2)
            m1.metric("Dice Score", f"{dice:.4f}")
            m2.metric("IoU Score", f"{iou:.4f}")

        # =========================
        # 🔹 Visualization
        # =========================
        st.subheader("Results")

        if num_classes == 1:
            pred_vis = (pred_mask * 255).astype(np.uint8)
        else:
            pred_vis = colorize_mask(pred_mask)
        col1, col2, col3 = st.columns(3)

        with col1:
            st.image(image, caption="Original Image", use_container_width=True)

        with col2:
            st.image(pred_vis, caption="Predicted Mask", clamp=True)

        with col3:
            if gt_mask is not None:
                if num_classes == 1:
                    gt_vis = (gt_mask * 255).astype(np.uint8)
                else:
                    gt_vis = colorize_mask(gt_mask)

                st.image(gt_vis, caption="Ground Truth", clamp=True)

    else:
        st.info("Upload an image to start inference.")


# =========================
# 🔹 RUN
# =========================
if __name__ == "__main__":
    main()