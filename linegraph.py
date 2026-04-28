import matplotlib.pyplot as plt
import numpy as np

# Datasets
datasets = ['FIVES', 'HRF', 'PRIME-FP20', 'DDR', 'IDRiD']

# Values
base_results = [0.9183, 0.8321, 0.5825, 0.4005, 0.5070]
your_results = [0.9139, 0.7493, 0.6607, 0.5766, 0.4633]

x = np.arange(len(datasets))

plt.figure()

# Line plots
plt.plot(x, base_results, marker='o', label='Base Paper')
plt.plot(x, your_results, marker='s', label='Our Model')

# Labels & title
plt.xlabel('Datasets')
plt.ylabel('Dice Score')
plt.title('Line Comparison with Base Paper')

# X-axis labels
plt.xticks(x, datasets)

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()