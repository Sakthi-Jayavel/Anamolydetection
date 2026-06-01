import numpy as np
import torch
import torch.nn.functional as F
from step4_relationshipdegradation import GraphAnomalyModel

X_nodes = np.load("X_nodes1.npy")
X_adj = np.load("X_adj1.npy")

def adj_to_edge_index(adj):
    edge_index = np.array(np.nonzero(adj))
    return torch.tensor(edge_index, dtype=torch.long)

# ============================
# MODEL
# ============================
model = GraphAnomalyModel(in_dim=7)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

model.train()

# ============================
# TRAIN ONLY ON NORMAL DATA
# ============================
EPOCHS = 5

for epoch in range(EPOCHS):

    total_loss = 0

    for i in range(len(X_nodes)):

        x = torch.tensor(X_nodes[i], dtype=torch.float)
        adj = X_adj[i]
        edge_index = adj_to_edge_index(adj)

        optimizer.zero_grad()

        recon, z = model(x, edge_index)

        # reconstruction loss
        loss = F.mse_loss(recon, x)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch} Loss: {total_loss:.4f}")

# save model
torch.save(model.state_dict(), "gat_model.pth")
print("Model saved")