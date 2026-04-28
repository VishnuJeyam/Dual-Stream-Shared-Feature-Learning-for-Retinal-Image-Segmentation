import numpy as np
import matplotlib.pyplot as plt

# Your Results
datasets_vessel = ["FIVES", "HRF", "PRIME"]
your_vessel = [0.9034, 0.8058, 0.5652]
base_vessel = [0.9183, 0.8321, 0.5825]

datasets_lesion = ["DDR", "IDRID"]
your_lesion = [0.3720, 0.4776]
base_lesion = [0.3755, 0.5070]
# Vessel
x = np.arange(len(datasets_vessel))
width = 0.35

plt.figure()
plt.bar(x - width/2, your_vessel, width, label="Your Model")
plt.bar(x + width/2, base_vessel, width, label="Base Paper")

plt.xticks(x, datasets_vessel)
plt.title("Vessel Segmentation (Dice)")
plt.xlabel("Dataset")
plt.ylabel("Dice Score")
plt.legend()
plt.grid()
plt.show()

# Lesion
x = np.arange(len(datasets_lesion))

plt.figure()
plt.bar(x - width/2, your_lesion, width, label="Your Model")
plt.bar(x + width/2, base_lesion, width, label="Base Paper")

plt.xticks(x, datasets_lesion)
plt.title("Lesion Segmentation (mDice)")
plt.xlabel("Dataset")
plt.ylabel("mDice Score")
plt.legend()
plt.grid()
plt.show()