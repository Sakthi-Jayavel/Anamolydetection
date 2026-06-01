import numpy as np
import torch

X_nodes = np.load("X_nodes1.npy")

print("X_nodes shape:", X_nodes.shape)

T, N, F = X_nodes.shape

all_edges = []

for t in range(T):

    x = X_nodes[t]

    # normalize
    x_norm = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    # attention similarity
    sim = np.dot(x_norm, x_norm.T)

    np.fill_diagonal(sim, 0)

    threshold = np.mean(sim) + np.std(sim)

    adj = np.where(sim > threshold, sim, 0)

    edge_index = np.array(np.nonzero(adj))

    all_edges.append(edge_index)

print("Total timesteps:", len(all_edges))

# SAVE PROPERLY FOR GNN
torch.save(all_edges, "edge_sequence.pt")

print("Saved edge_sequence.pt")