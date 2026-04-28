import matplotlib.pyplot as plt
import numpy as np

datasets = ['FIVES', 'HRF', 'PRIME-FP20', 'DDR', 'IDRiD']

# Best competing models (from table)
other_models = [0.9210, 0.8287, 0.5786, 0.4005, 0.4099]

# Your results
your_results = [0.9139, 0.7493, 0.6607, 0.5766, 0.4633]

x = np.arange(len(datasets))
width = 0.35

plt.figure()
plt.bar(x - width/2, other_models, width, label='Best Existing Models')
plt.bar(x + width/2, your_results, width, label='Your Model')

plt.xlabel('Datasets')
plt.ylabel('Dice Score')
plt.title('Comparison with Other Models')
plt.xticks(x, datasets)
plt.legend()

plt.tight_layout()
plt.show()