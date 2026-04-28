import matplotlib.pyplot as plt
import numpy as np

# =========================
# 🔹 DATA
# =========================

# Vessel
datasets_vessel = ["FIVES", "HRF", "PRIME"]
your_vessel = [0.9034, 0.8058, 0.5652]
base_vessel = [0.9183, 0.8321, 0.5825]

# Lesion
datasets_lesion = ["DDR", "IDRID"]
your_lesion = [0.3720, 0.4776]
base_lesion = [0.3755, 0.5070]

# =========================
# 🔹 CREATE SUBPLOTS
# =========================

fig, axs = plt.subplots(2, 2, figsize=(12, 8))

# =========================
# 🔹 (1) Vessel - Line Graph
# =========================
axs[0, 0].plot(datasets_vessel, your_vessel, marker='o', label="Your Model")
axs[0, 0].plot(datasets_vessel, base_vessel, marker='o', label="Base Paper")
axs[0, 0].set_title("Vessel Segmentation (Line)")
axs[0, 0].set_xlabel("Dataset")
axs[0, 0].set_ylabel("Dice")
axs[0, 0].legend()
axs[0, 0].grid()

# =========================
# 🔹 (2) Vessel - Bar Graph
# =========================
x = np.arange(len(datasets_vessel))
width = 0.35

axs[0, 1].bar(x - width/2, your_vessel, width, label="Your Model")
axs[0, 1].bar(x + width/2, base_vessel, width, label="Base Paper")
axs[0, 1].set_xticks(x)
axs[0, 1].set_xticklabels(datasets_vessel)
axs[0, 1].set_title("Vessel Segmentation (Bar)")
axs[0, 1].set_xlabel("Dataset")
axs[0, 1].set_ylabel("Dice")
axs[0, 1].legend()
axs[0, 1].grid()

# =========================
# 🔹 (3) Lesion - Line Graph
# =========================
axs[1, 0].plot(datasets_lesion, your_lesion, marker='o', label="Your Model")
axs[1, 0].plot(datasets_lesion, base_lesion, marker='o', label="Base Paper")
axs[1, 0].set_title("Lesion Segmentation (Line)")
axs[1, 0].set_xlabel("Dataset")
axs[1, 0].set_ylabel("mDice")
axs[1, 0].legend()
axs[1, 0].grid()

# =========================
# 🔹 (4) Lesion - Bar Graph
# =========================
x2 = np.arange(len(datasets_lesion))

axs[1, 1].bar(x2 - width/2, your_lesion, width, label="Your Model")
axs[1, 1].bar(x2 + width/2, base_lesion, width, label="Base Paper")
axs[1, 1].set_xticks(x2)
axs[1, 1].set_xticklabels(datasets_lesion)
axs[1, 1].set_title("Lesion Segmentation (Bar)")
axs[1, 1].set_xlabel("Dataset")
axs[1, 1].set_ylabel("mDice")
axs[1, 1].legend()
axs[1, 1].grid()

# =========================
# 🔹 FINAL TOUCH
# =========================
plt.tight_layout()
plt.show()