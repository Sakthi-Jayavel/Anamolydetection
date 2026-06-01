import numpy as np

print("X_nodes :", np.load("X_nodes1.npy").shape)
print("X_adj   :", np.load("X_adj1.npy").shape)
print("labels  :", np.load("labels_aligned_fixed1.npy").shape)
print("scores  :", np.load("scores.npy").shape)