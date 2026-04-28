# test.py

import torch
from torch.utils.data import DataLoader

from config import Config

from ds_datasets.fives_dataset import FIVESDataset
from ds_datasets.ddr_dataset import DDRDataset

from models.full_model import DualStreamModel

from utils.metrics import (
    dice_score, iou_score,
    mcc_score, bm_score,
    multiclass_dice, multiclass_iou, multiclass_auc
)

from utils.visualize import visualize_sample


def get_dataset():
    if Config.DATASET in ["FIVES", "HRF", "PRIME"]:
        return FIVESDataset(
            Config.TEST_IMG_DIR,
            Config.TEST_MASK_DIR,
            is_train=False
        )
    elif Config.DATASET in ["DDR", "IDRID"]:
        return DDRDataset(
            Config.TEST_IMG_DIR,
            Config.TEST_MASK_DIR,
            is_train=False
        )


def test():
    device = Config.DEVICE

    test_dataset = get_dataset()

    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=Config.PIN_MEMORY
    )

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

    total_dice = total_iou = total_mcc = total_bm = 0
    total_mdice = total_miou = total_mauc = 0

    # =========================
    # 🔹 Testing Loop
    # =========================
    with torch.no_grad():
        for i, (images, masks) in enumerate(test_loader):
            images = images.to(device)
            masks = masks.to(device)

            Oseg, Osr = model(images)

            # ✅ FIX: metrics INSIDE loop
            if Config.NUM_CLASSES == 1:
                total_dice += dice_score(Oseg, masks)
                total_iou += iou_score(Oseg, masks)
                total_mcc += mcc_score(Oseg, masks)
                total_bm += bm_score(Oseg, masks)

            else:
                total_mdice += multiclass_dice(Oseg, masks, Config.NUM_CLASSES)
                total_miou += multiclass_iou(Oseg, masks, Config.NUM_CLASSES)
                total_mauc += multiclass_auc(Oseg, masks, Config.NUM_CLASSES)

            # =========================
            # 🔥 Visualization
            # =========================
            if i < 3:
                for j in range(min(images.size(0), 2)):
                    visualize_sample(
                        images[j],
                        masks[j],
                        Oseg[j],
                        Osr[j],
                        save=True,
                        save_path="results",
                        filename=f"{Config.DATASET}_sample_{i}_{j}.png",
                        show=False,
                        num_classes=Config.NUM_CLASSES
                    )

    # =========================
    # 🔹 Results
    # =========================
    print("\n📊 Test Results:")

    if Config.NUM_CLASSES == 1:
        print(f"Dice: {total_dice / len(test_loader):.4f}")
        print(f"IoU:  {total_iou / len(test_loader):.4f}")
        print(f"MCC:  {total_mcc / len(test_loader):.4f}")
        print(f"BM:   {total_bm / len(test_loader):.4f}")

    else:
        print(f"mDice: {total_mdice / len(test_loader):.4f}")
        print(f"mIoU:  {total_miou / len(test_loader):.4f}")
        print(f"mAUC:  {total_mauc / len(test_loader):.4f}")


if __name__ == "__main__":
    test()