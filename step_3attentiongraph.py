import numpy as np

X_nodes = np.load("X_nodes1.npy")

num_windows, num_nodes, feat_dim = X_nodes.shape

K = 5

all_adj = []

for w in range(num_windows):

    x = X_nodes[w]

    # normalize
    x_norm = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    attention = np.dot(x_norm, x_norm.T)
    np.fill_diagonal(attention, 0)

    threshold = np.mean(attention) + np.std(attention)
    attention = np.where(attention > threshold, attention, 0)

    adj = np.zeros_like(attention)

    for i in range(num_nodes):

        topk = np.argsort(attention[i])[-K:]

        for j in topk:
            adj[i, j] = attention[i, j]

    all_adj.append(adj)

all_adj = np.array(all_adj)

print("Adjacency:", all_adj.shape)

np.save("X_adj1.npy", all_adj)