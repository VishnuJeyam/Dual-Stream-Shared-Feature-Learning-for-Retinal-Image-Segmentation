# utils/augmentations.py

import cv2
import numpy as np
import random
from config import Config


# =========================
# 🔹 Resize + Normalize
# =========================
def preprocess_image(image, mask):
    # Resize
    image = cv2.resize(image, (Config.IMG_SIZE, Config.IMG_SIZE))
    mask = cv2.resize(mask, (Config.IMG_SIZE, Config.IMG_SIZE), interpolation=cv2.INTER_NEAREST)

    # Normalize image [0,1]
    image = image / 255.0

    # 🔥 IMPORTANT FIX
    if Config.NUM_CLASSES == 1:
        # Binary only
        mask = (mask > 0).astype(np.float32)
    else:
        # Multi-class → KEEP labels
        mask = mask.astype(np.uint8)

    return image, mask


# =========================
# 🔹 Basic Augmentations
# =========================
def random_flip(image, mask):
    if random.random() > 0.5:
        image = np.fliplr(image)
        mask = np.fliplr(mask)

    if random.random() > 0.5:
        image = np.flipud(image)
        mask = np.flipud(mask)

    return image, mask


def random_rotate(image, mask):
    if random.random() > 0.5:
        angle = random.choice([90, 180, 270])
        image = np.rot90(image, k=angle // 90)
        mask = np.rot90(mask, k=angle // 90)

    return image, mask


# =========================
# 🔹 Motion Blur
# =========================
def motion_blur(image, kernel_size=15):
    kernel = np.zeros((kernel_size, kernel_size))
    kernel[kernel_size // 2, :] = np.ones(kernel_size)
    kernel = kernel / kernel_size

    return cv2.filter2D(image, -1, kernel)


# =========================
# 🔹 Downsampling
# =========================
def downsample(image, scale=2):
    h, w = image.shape[:2]
    small = cv2.resize(image, (w // scale, h // scale))
    return cv2.resize(small, (w, h))


# =========================
# 🔹 Combined Degradation
# =========================
def apply_degradation(image):
    if Config.APPLY_DOWNSAMPLE and random.random() < 0.3:
        image = downsample(image, Config.DOWNSAMPLE_SCALE)

    if Config.APPLY_BLUR and random.random() < Config.BLUR_PROB:
        image = motion_blur(image)

    return image


# =========================
# 🔹 Full Pipeline
# =========================
def augment(image, mask):
    # Step 1: spatial augmentations
    image, mask = random_flip(image, mask)
    image, mask = random_rotate(image, mask)

    # Step 2: degradation ONLY on image
    image = apply_degradation(image)

    # Step 3: preprocess
    image, mask = preprocess_image(image, mask)

    return image, mask