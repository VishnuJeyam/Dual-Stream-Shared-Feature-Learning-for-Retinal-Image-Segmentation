# train.py

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import Config

# 🔥 Dataset imports
from ds_datasets.fives_dataset import FIVESDataset
from ds_datasets.ddr_dataset import DDRDataset

from models.full_model import DualStreamModel
from utils.losses import CombinedLoss

# 🔥 Metrics
from utils.metrics import (
    dice_score, iou_score,
    multiclass_dice, multiclass_iou
)


# =========================
# 🔹 Dataset Selector
# =========================
def get_dataset(is_train=True):
    if Config.DATASET in ["FIVES", "HRF", "PRIME"]:
        if is_train:
            return FIVESDataset(Config.TRAIN_IMG_DIR, Config.TRAIN_MASK_DIR, True)
        else:
            return FIVESDataset(Config.TEST_IMG_DIR, Config.TEST_MASK_DIR, False)

    elif Config.DATASET in ["DDR", "IDRID"]:
        if is_train:
            return DDRDataset(Config.TRAIN_IMG_DIR, Config.TRAIN_MASK_DIR, True)
        else:
            return DDRDataset(Config.TEST_IMG_DIR, Config.TEST_MASK_DIR, False)
    else:
        raise ValueError("Invalid dataset selected")


# =========================
# 🔹 Train One Epoch
# =========================
def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0

    for images, masks in tqdm(loader):
        images = images.to(device)
        masks = masks.to(device)

        sr_targets = images.clone()

        optimizer.zero_grad()

        # Forward
        Oseg, Osr = model(images)

        # Loss
        loss, seg_loss, sr_loss = loss_fn(Oseg, Osr, masks, sr_targets)

        loss.backward()

        # 🔥 Gradient clipping (prevents exploding gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# =========================
# 🔹 Validation
# =========================
def validate(model, loader, device):
    model.eval()

    total_dice = 0
    total_iou = 0

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            Oseg, _ = model(images)

            if Config.NUM_CLASSES == 1:
                total_dice += dice_score(Oseg, masks)
                total_iou += iou_score(Oseg, masks)
            else:
                total_dice += multiclass_dice(Oseg, masks, Config.NUM_CLASSES)
                total_iou += multiclass_iou(Oseg, masks, Config.NUM_CLASSES)

    return total_dice / len(loader), total_iou / len(loader)


# =========================
# 🔹 Main Training
# =========================
def train():
    device = Config.DEVICE

    print("===================================")
    print(f"🚀 Running Project - Dataset: {Config.DATASET}")
    print("===================================")

    # =========================
    # 🔹 Dataset
    # =========================
    train_dataset = get_dataset(is_train=True)
    val_dataset = get_dataset(is_train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY
    )

    # =========================
    # 🔹 Model
    # =========================
    model = DualStreamModel(
        in_channels=Config.IN_CHANNELS,
        num_classes=Config.NUM_CLASSES
    ).to(device)

    # =========================
    # 🔹 Resume Training (optional)
    # =========================
    if Config.PRETRAINED:
        print("🔁 Loading pretrained model for fine-tuning...")
        state_dict = torch.load(Config.PRETRAINED_PATH, map_location=device)
        model.load_state_dict(state_dict, strict=False)
    else:
        try:
            model.load_state_dict(
                torch.load(f"{Config.SAVE_DIR}/{Config.MODEL_NAME}", map_location=device)
                )
            print("✅ Resuming training...")
        except:
            print("⚠️ Training from scratch...")
    
    if Config.FREEZE_ENCODER:
        print("🔒 Freezing encoder...")
        for param in model.encoder.parameters():
            param.requires_grad = False
    # =========================
    # 🔹 Loss + Optimizer
    # =========================
    loss_fn = CombinedLoss(
        num_classes=Config.NUM_CLASSES,
        alpha=1.0,
        beta=0.001   # 🔥 SR reduced importance
    )

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=Config.LEARNING_RATE
        )

    # 🔥 Scheduler (VERY IMPORTANT)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=1,
    )

    # =========================
    # 🔹 Training Loop
    # =========================
    best_dice = 0

    for epoch in range(Config.EPOCHS):
        if epoch == 5 and Config.FREEZE_ENCODER:
            print("🔓 Unfreezing encoder...")
            for param in model.encoder.parameters():
                param.requires_grad = True
            optimizer = torch.optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=1e-5   # smaller LR for fine-tuning
                )
        print(f"\nEpoch [{epoch+1}/{Config.EPOCHS}]")

        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)

        val_dice, val_iou = validate(model, val_loader, device)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Dice: {val_dice:.4f} | Val IoU: {val_iou:.4f}")

        # 🔥 LR scheduler step
        scheduler.step(val_dice)
        no_improve_epochs = 0

        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            no_improve_epochs = 0
            if Config.PRETRAINED:
                save_name = f"{Config.DATASET}3_finetuned.pth"
            else:
                save_name = Config.MODEL_NAME
            torch.save(model.state_dict(), f"{Config.SAVE_DIR}/{save_name}")
            #torch.save(model.state_dict(), f"{Config.SAVE_DIR}/{Config.MODEL_NAME}")
            print("✅ Best model saved!")
        else:
            no_improve_epochs += 1
        if no_improve_epochs >= 5:
            print("⛔ Early stopping")
            break

    print("\n🎉 Training Completed!")


if __name__ == "__main__":
    train()