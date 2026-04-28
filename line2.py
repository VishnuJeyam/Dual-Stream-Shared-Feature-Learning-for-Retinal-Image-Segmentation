models = ["U-Net", "SA-UNet", "CogSeg", "Your Model", "Base Paper"]
hrf_scores = [0.7585, 0.7573, 0.8014, 0.8058, 0.8321]

plt.figure()
plt.plot(models, hrf_scores, marker='o')
plt.title("HRF Dataset Comparison (Dice)")
plt.xlabel("Models")
plt.ylabel("Dice Score")
plt.grid()
plt.xticks(rotation=30)
plt.show()