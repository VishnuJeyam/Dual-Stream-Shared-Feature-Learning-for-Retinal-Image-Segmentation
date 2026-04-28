import matplotlib.pyplot as plt
import numpy as np

# Datasets
datasets = ['FIVES', 'HRF', 'PRIME-FP20', 'DDR', 'IDRiD']

# Base paper (Ours*)
base_results = [0.9183, 0.8321, 0.5825, 0.4005, 0.5070]

# Your updated results
your_results = [0.9139, 0.7493, 0.6607, 0.5766, 0.4633]

x = np.arange(len(datasets))
width = 0.35

plt.figure()
plt.bar(x - width/2, base_results, width, label='Base Paper')
plt.bar(x + width/2, your_results, width, label='Your Model')

plt.xlabel('Datasets')
plt.ylabel('Dice Score')
plt.title('Comparison with Base Paper')
plt.xticks(x, datasets)
plt.legend()

plt.tight_layout()
plt.show()