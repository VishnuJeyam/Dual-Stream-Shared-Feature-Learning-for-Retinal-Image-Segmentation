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

# Combine datasets
datasets_all = datasets_vessel + datasets_lesion
your_all = your_vessel + your_lesion
base_all = base_vessel + base_lesion

# =========================
# 🔹 CREATE SUBPLOTS (2 ONLY)
# =========================

fig, axs = plt.subplots(1, 2, figsize=(14, 5))

# =========================
# 🔹 (1) LINE GRAPH
# =========================
axs[0].plot(datasets_all, your_all, marker='o', label="Your Model")
axs[0].plot(datasets_all, base_all, marker='o', label="Base Paper")

axs[0].set_title("Segmentation Performance (Line)")
axs[0].set_xlabel("Dataset")
axs[0].set_ylabel("Dice / mDice")
axs[0].legend()
axs[0].grid()

# =========================
# 🔹 (2) BAR GRAPH
# =========================
x = np.arange(len(datasets_all))
width = 0.35

axs[1].bar(x - width/2, your_all, width, label="Your Model")
axs[1].bar(x + width/2, base_all, width, label="Base Paper")

axs[1].set_xticks(x)
axs[1].set_xticklabels(datasets_all)

axs[1].set_title("Segmentation Performance (Bar)")
axs[1].set_xlabel("Dataset")
axs[1].set_ylabel("Dice / mDice")
axs[1].legend()
axs[1].grid()

# =========================
# 🔹 FINAL TOUCH
# =========================
plt.suptitle("Vessel and Lesion Segmentation Comparison", fontsize=14)
plt.tight_layout()
plt.show()