#This code loads only one channel P1 from the training data, creates windows of size 100 with a stride of 10, and computes the correlation matrix for the first window. The shape of the windows and the correlation matrix is printed at the end.
import numpy as np

WINDOW = 100
STRIDE = 10

x = np.load("F:\\Ph.D\\jexp\\data\\SMAP_MSL\\data\\data\\train\\P-1.npy")

windows = []

for start in range(0, len(x)-WINDOW+1, STRIDE):
    end = start + WINDOW
    windows.append(x[start:end])

windows = np.array(windows)

print(windows.shape)


window = windows[0]

corr = np.corrcoef(window.T)
corr = np.nan_to_num(
    corr,
    nan=0.0,
    posinf=0.0,
    neginf=0.0
)
print(corr.shape)

#visualize the correlation matrix
import matplotlib.pyplot as plt

plt.imshow(corr)
plt.colorbar()
plt.show()

#thresholding the correlation matrix to create an adjacency matrix for a graph representation of the data
print("=================================")
THRESHOLD = 0.3

adj = np.abs(corr)

adj[adj < THRESHOLD] = 0

print(adj)

#compute node features for each channel in the window
print("=================================")
node_features = []

for i in range(window.shape[1]):
    signal = window[:, i]

    node_features.append([
        np.mean(signal),
        np.std(signal),
        np.min(signal),
        np.max(signal)
    ])

node_features = np.array(node_features)

print(node_features.shape)

import numpy as np

x_train = np.load("F:\\Ph.D\\jexp\\data\\SMAP_MSL\\data\\data\\train\\P-1.npy")
x_test  = np.load("F:\\Ph.D\\jexp\\data\\SMAP_MSL\\data\\data\\test\\P-1.npy")

print("Train:", x_train.shape)
print("Test :", x_test.shape)
