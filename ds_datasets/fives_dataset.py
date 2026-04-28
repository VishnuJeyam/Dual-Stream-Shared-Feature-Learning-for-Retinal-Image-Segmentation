# datasets/fives_dataset.py

import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from utils.augmentations import augment
from config import Config


class FIVESDataset(Dataset):
    def __init__(self, image_dir, mask_dir, is_train=True):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.is_train = is_train

        # Get all image filenames
        self.images = sorted(os.listdir(image_dir))

        # Supported mask extensions
        self.mask_extensions = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif"]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        # =========================
        # 🔹 Load Image
        # =========================
        img_name = self.images[index]
        base_name = os.path.splitext(img_name)[0]

        img_path = os.path.join(self.image_dir, img_name)

        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Image not found: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # =========================
        # 🔹 Load Mask (Flexible)
        # =========================
        mask = None

        # Try matching same name with different extensions
        for ext in self.mask_extensions:
            mask_path = os.path.join(self.mask_dir, base_name + ext)
            if os.path.exists(mask_path):
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                break

        # If still not found → try exact filename (fallback)
        if mask is None:
            fallback_path = os.path.join(self.mask_dir, img_name)
            if os.path.exists(fallback_path):
                mask = cv2.imread(fallback_path, cv2.IMREAD_GRAYSCALE)

        # Final check
        if mask is None:
            raise ValueError(f"❌ Mask not found for image: {img_name}")

        # =========================
        # 🔹 Apply Augmentation
        # =========================
        if self.is_train:
            image, mask = augment(image, mask)
        else:
            image = cv2.resize(image, (Config.IMG_SIZE, Config.IMG_SIZE))
            mask = cv2.resize(mask, (Config.IMG_SIZE, Config.IMG_SIZE), interpolation=cv2.INTER_NEAREST)

            image = image / 255.0
            mask = (mask > 0).astype(np.float32)

        # =========================
        # 🔹 Convert to Tensor
        # =========================
        image = np.transpose(image, (2, 0, 1))  # HWC → CHW
        image = torch.tensor(image, dtype=torch.float32)

        mask = np.expand_dims(mask, axis=0)
        mask = torch.tensor(mask, dtype=torch.float32)

        return image, mask