import numpy as np
import torch
from step4_relationshipdegradation import GraphAnomalyModel

X_nodes = np.load("X_nodes1.npy")
X_adj = np.load("X_adj1.npy")

def adj_to_edge_index(adj):
    edge_index = np.array(np.nonzero(adj))
    return torch.tensor(edge_index, dtype=torch.long)

# ============================
# LOAD MODEL
# ============================
model = GraphAnomalyModel(in_dim=7)
model.load_state_dict(torch.load("gat_model.pth"))
model.eval()

anomaly_scores = []

for i in range(len(X_nodes)):

    x = torch.tensor(X_nodes[i], dtype=torch.float)
    adj = X_adj[i]
    edge_index = adj_to_edge_index(adj)

    with torch.no_grad():
        recon, z = model(x, edge_index)

    # reconstruction error = anomaly score
    error = torch.mean((recon - x) ** 2).item()

    anomaly_scores.append(error)

anomaly_scores = np.array(anomaly_scores)

print("Anomaly scores computed:", anomaly_scores.shape)

# ============================
# LEARNED THRESHOLD (IMPORTANT)
# ============================
threshold = np.mean(anomaly_scores) + 2 * np.std(anomaly_scores)

anomalies = anomaly_scores > threshold

print("Detected anomalies:", np.sum(anomalies))

np.save("anomaly_scores.npy", anomaly_scores)