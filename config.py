# config.py

import os
import torch


class Config:
    # ======================
    # 🔹 General Settings
    # ======================
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

    # ======================
    # 🔹 Dataset Selection
    # ======================
    DATASET = "IDRID"   # Options: "FIVES", "DDR"

    # 🔥 Fine-tuning settings
    PRETRAINED = False
    PRETRAINED_PATH = "checkpoints/DDR_model.pth"
    FREEZE_ENCODER = False

    # ======================
    # 🔹 Image Settings
    # ======================
    IMG_SIZE = 512       # Resize images to 512x512
    IN_CHANNELS = 3      # RGB images

    # ======================
    # 🔹 Task Settings
    # ======================
    # Automatically set based on dataset
    if DATASET == "FIVES":
        NUM_CLASSES = 1   # Binary segmentation
    elif DATASET == "DDR":
        NUM_CLASSES = 5  # Multi-class lesion segmentation
    elif DATASET == "HRF":
        NUM_CLASSES = 1
    elif DATASET == "PRIME":
        NUM_CLASSES = 1
    elif DATASET == "IDRID":
        NUM_CLASSES = 5
    # ======================
    # 🔹 Training Settings
    # ======================
    BATCH_SIZE = 2
    EPOCHS = 100
    #LEARNING_RATE = 5e-6 #5e-6 for fine tune #1e-4 for scratch
    #LEARNING_RATE = 1e-4   # if training head
    LEARNING_RATE = 3e-5   # if full fine-tuning 

    NUM_WORKERS = 2
    PIN_MEMORY = True

    # ======================
    # 🔹 Degradation Settings (Your Novelty 🔥)
    # ======================
    APPLY_BLUR = True
    BLUR_PROB = 0.3

    APPLY_DOWNSAMPLE = True
    DOWNSAMPLE_SCALE = 2   # 2x downsample

    # ======================
    # 🔹 Paths
    # ======================
    BASE_PATH = "data"

    if DATASET == "FIVES":
        TRAIN_IMG_DIR = "data/FIVES/train/images"
        TRAIN_MASK_DIR = "data/FIVES/train/masks"
        TEST_IMG_DIR = "data/FIVES/test/images"
        TEST_MASK_DIR = "data/FIVES/test/masks"

    elif DATASET == "DDR":
        TRAIN_IMG_DIR = "data/DDR3/train/images"
        TRAIN_MASK_DIR = "data/DDR3/train/masks"
        TEST_IMG_DIR = "data/DDR3/test/images"
        TEST_MASK_DIR = "data/DDR3/test/masks"
    
    elif DATASET == "HRF":
        TRAIN_IMG_DIR = "data/HRF/train/images"
        TRAIN_MASK_DIR = "data/HRF/train/masks"
        TEST_IMG_DIR = "data/HRF/test/images"
        TEST_MASK_DIR = "data/HRF/test/masks"
    
    elif DATASET == "PRIME":
        TRAIN_IMG_DIR = "data/PRIME/train/images"
        TRAIN_MASK_DIR = "data/PRIME/train/masks"
        TEST_IMG_DIR = "data/PRIME/test/images"
        TEST_MASK_DIR = "data/PRIME/test/masks"
    elif DATASET == "IDRID":
        TRAIN_IMG_DIR = "data/IDRID/train/images"
        TRAIN_MASK_DIR = "data/IDRID/train/masks"
        TEST_IMG_DIR = "data/IDRID/test/images"
        TEST_MASK_DIR = "data/IDRID/test/masks"

    # ======================
    # 🔹 Model Saving
    # ======================
    SAVE_DIR = "checkpoints"
    os.makedirs(SAVE_DIR, exist_ok=True)

    #MODEL_NAME = f"{DATASET}_model.pth"
    MODEL_NAME = "IDRID3_finetuned.pth"

    # ======================
    # 🔹 Logging
    # ======================
    PRINT_FREQ = 10