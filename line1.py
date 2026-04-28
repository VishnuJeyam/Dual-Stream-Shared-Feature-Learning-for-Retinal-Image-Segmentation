import matplotlib.pyplot as plt

# Your Results
datasets_vessel = ["FIVES", "HRF", "PRIME"]
your_vessel = [0.9034, 0.8058, 0.5652]
base_vessel = [0.9183, 0.8321, 0.5825]

datasets_lesion = ["DDR", "IDRID"]
your_lesion = [0.3720, 0.4776]
base_lesion = [0.3755, 0.5070]
# Vessel
plt.figure()
plt.plot(datasets_vessel, your_vessel, marker='o', label="Your Model")
plt.plot(datasets_vessel, base_vessel, marker='o', label="Base Paper")
plt.title("Vessel Segmentation (Dice)")
plt.xlabel("Dataset")
plt.ylabel("Dice Score")
plt.legend()
plt.grid()
plt.show()

# Lesion
plt.figure()
plt.plot(datasets_lesion, your_lesion, marker='o', label="Your Model")
plt.plot(datasets_lesion, base_lesion, marker='o', label="Base Paper")
plt.title("Lesion Segmentation (mDice)")
plt.xlabel("Dataset")
plt.ylabel("mDice Score")
plt.legend()
plt.grid()
plt.show()