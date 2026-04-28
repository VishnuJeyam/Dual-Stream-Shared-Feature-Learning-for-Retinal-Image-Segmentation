import matplotlib.pyplot as plt

# =========================
# 🔹 DATA
# =========================

models_fives = ["U-Net", "SA-UNet", "CogSeg", "Your"]
fives_scores = [0.88, 0.89, 0.90, 0.9034]

models_hrf = ["U-Net", "SA-UNet", "CogSeg", "Your"]
hrf_scores = [0.7585, 0.7573, 0.8014, 0.8058]

models_prime = ["U-Net", "SA-UNet", "CogSeg", "Your"]
prime_scores = [0.50, 0.52, 0.56, 0.5652]

models_ddr = ["U-Net", "DenseUNet", "PMCNNet", "SS-MAF", "Your"]
ddr_scores = [0.294, 0.195, 0.227, 0.4005, 0.3720]

models_idrid = ["U-Net", "DenseUNet", "PMCNNet", "SS-MAF", "Your"]
idrid_scores = [0.40, 0.30, 0.35, 0.50, 0.4776]

# =========================
# 🔹 SUBPLOTS (3x2)
# =========================

fig, axs = plt.subplots(3, 2, figsize=(12, 10))
axs = axs.flatten()

# =========================
# 🔹 PROFESSIONAL PLOT FUNCTION
# =========================
def plot_graph(ax, models, scores, title, ylabel=None):
    
    # Plot line
    ax.plot(models, scores, linewidth=2.5, marker='o')

    # Highlight YOUR MODEL
    ax.scatter(models[-1], scores[-1], s=120, marker='D', label="Your Model")

    # Annotate your value
    ax.text(models[-1], scores[-1], f"{scores[-1]:.3f}",
            fontsize=9, ha='left', va='bottom')

    # Titles & labels
    ax.set_title(title, fontsize=11, fontweight='bold')
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10)

    # Style
    ax.tick_params(axis='x', rotation=30)
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)

# =========================
# 🔹 PLOTS
# =========================

plot_graph(axs[0], models_fives, fives_scores, "FIVES", "Dice")
plot_graph(axs[1], models_hrf, hrf_scores, "HRF")
plot_graph(axs[2], models_prime, prime_scores, "PRIME")
plot_graph(axs[3], models_ddr, ddr_scores, "DDR", "mDice")
plot_graph(axs[4], models_idrid, idrid_scores, "IDRID")

# Hide last empty plot
axs[5].axis('off')

# =========================
# 🔹 FINAL TOUCH
# =========================
plt.suptitle("Dataset-wise Performance Comparison with Other Models", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()