# datasets/ddr_dataset.py

import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset

from config import Config
from utils.augmentations import augment, preprocess_image


class DDRDataset(Dataset):
    def __init__(self, image_dir, mask_dir, is_train=True):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.is_train = is_train

        self.images = sorted(os.listdir(image_dir))
        self.extensions = [".tif", ".tiff", ".png", ".jpg", ".jpeg"]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img_name = self.images[index]
        base_name = os.path.splitext(img_name)[0]

        # =========================
        # 🔹 Load Image
        # =========================
        img_path = os.path.join(self.image_dir, img_name)

        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Image not found: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # =========================
        # 🔹 Mask Loader
        # =========================
        def load_mask(folder):
            mask = None

            if Config.DATASET == "DDR":
                for ext in self.extensions:
                    path = os.path.join(self.mask_dir, folder, base_name + ext)
                    if os.path.exists(path):
                        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                        break

            elif Config.DATASET == "IDRID":
                for ext in self.extensions:
                    path = os.path.join(
                        self.mask_dir,
                        folder,
                        f"{base_name}_{folder}{ext}"
                    )
                    if os.path.exists(path):
                        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                        break

            if mask is None:
                mask = np.zeros((Config.IMG_SIZE, Config.IMG_SIZE), dtype=np.uint8)

            return mask

        # =========================
        # 🔹 Load all masks
        # =========================
        mask_ma = load_mask("MA")
        mask_he = load_mask("HE")
        mask_ex = load_mask("EX")
        mask_se = load_mask("SE")

        # Resize BEFORE combining (important)
        mask_ma = cv2.resize(mask_ma, (Config.IMG_SIZE, Config.IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        mask_he = cv2.resize(mask_he, (Config.IMG_SIZE, Config.IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        mask_ex = cv2.resize(mask_ex, (Config.IMG_SIZE, Config.IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        mask_se = cv2.resize(mask_se, (Config.IMG_SIZE, Config.IMG_SIZE), interpolation=cv2.INTER_NEAREST)

        # =========================
        # 🔥 MULTI-CLASS MASK
        # =========================
        mask = np.zeros((Config.IMG_SIZE, Config.IMG_SIZE), dtype=np.uint8)

        mask[mask_ma > 0] = 1
        mask[mask_he > 0] = 2
        mask[mask_ex > 0] = 3
        mask[mask_se > 0] = 4

        # =========================
        # 🔹 Augmentation
        # =========================
        if self.is_train:
            image, mask = augment(image, mask)
        else:
            image, mask = preprocess_image(image, mask)
        
        #print("Mask unique:", np.unique(mask))
        # 🔥 CRITICAL SAFETY (avoid float masks)
        mask = mask.astype(np.uint8)
        

        # =========================
        # 🔹 Convert to tensor
        # =========================
        image = np.transpose(image, (2, 0, 1))
        image = torch.tensor(image, dtype=torch.float32)

        mask = torch.tensor(mask, dtype=torch.long)

        return image, mask