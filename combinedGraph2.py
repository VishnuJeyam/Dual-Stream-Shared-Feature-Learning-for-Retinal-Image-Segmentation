import matplotlib.pyplot as plt
import numpy as np

# =========================
# 🔹 DATA
# =========================

# Vessel datasets (Your vs Base)
datasets_vessel = ["FIVES", "HRF", "PRIME"]
your_vessel = [0.9034, 0.8058, 0.5652]
base_vessel = [0.9183, 0.8321, 0.5825]

# Lesion datasets (Your vs Base)
datasets_lesion = ["DDR", "IDRID"]
your_lesion = [0.3720, 0.4776]
base_lesion = [0.3755, 0.5070]

# Other models (HRF)
models_hrf = ["U-Net", "SA-UNet", "CogSeg", "Your", "Base"]
hrf_scores = [0.7585, 0.7573, 0.8014, 0.8058, 0.8321]

# Other models (DDR)
models_ddr = ["U-Net", "DenseUNet", "PMCNNet", "SS-MAF", "Your", "Base"]
ddr_scores = [0.294, 0.195, 0.227, 0.4005, 0.3720, 0.3755]

# =========================
# 🔹 SUBPLOTS
# =========================

fig, axs = plt.subplots(2, 2, figsize=(14, 10))

# =========================
# 🔹 (1) Vessel Dataset Comparison (Line)
# =========================
axs[0, 0].plot(datasets_vessel, your_vessel, marker='o', label="Your Model")
axs[0, 0].plot(datasets_vessel, base_vessel, marker='o', label="Base Paper")
axs[0, 0].set_title("Vessel Segmentation (Dataset-wise)")
axs[0, 0].set_xlabel("Dataset")
axs[0, 0].set_ylabel("Dice")
axs[0, 0].legend()
axs[0, 0].grid()

# =========================
# 🔹 (2) Vessel Model Comparison (HRF)
# =========================
axs[0, 1].bar(models_hrf, hrf_scores)
axs[0, 1].set_title("HRF Model Comparison")
axs[0, 1].set_xlabel("Models")
axs[0, 1].set_ylabel("Dice")
axs[0, 1].tick_params(axis='x', rotation=30)
axs[0, 1].grid()

# =========================
# 🔹 (3) Lesion Dataset Comparison (Line)
# =========================
axs[1, 0].plot(datasets_lesion, your_lesion, marker='o', label="Your Model")
axs[1, 0].plot(datasets_lesion, base_lesion, marker='o', label="Base Paper")
axs[1, 0].set_title("Lesion Segmentation (Dataset-wise)")
axs[1, 0].set_xlabel("Dataset")
axs[1, 0].set_ylabel("mDice")
axs[1, 0].legend()
axs[1, 0].grid()

# =========================
# 🔹 (4) Lesion Model Comparison (DDR)
# =========================
axs[1, 1].bar(models_ddr, ddr_scores)
axs[1, 1].set_title("DDR Model Comparison")
axs[1, 1].set_xlabel("Models")
axs[1, 1].set_ylabel("mDice")
axs[1, 1].tick_params(axis='x', rotation=30)
axs[1, 1].grid()

# =========================
# 🔹 FINAL TOUCH
# =========================
plt.suptitle("Performance Comparison with Base Paper and Other Models", fontsize=14)
plt.tight_layout()
plt.show()