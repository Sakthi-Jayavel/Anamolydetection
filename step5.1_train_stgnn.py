import numpy as np
import torch
import torch.nn.functional as F
from step4one_stgnn import STGNN, SpatialGAT, TemporalGRU


# =========================
# LOAD DATA
# =========================

X_nodes = np.load("X_nodes1.npy")

edge_seq = torch.load("edge_sequence.pt", map_location="cpu", weights_only=False)
from sklearn.preprocessing import OneHotEncoder

context_labels = np.load("context_labels.npy")

encoder = OneHotEncoder(sparse_output=False)

context_onehot = encoder.fit_transform(
    context_labels.reshape(-1, 1)
)

num_windows = X_nodes.shape[0]
num_nodes = X_nodes.shape[1]

context_expanded = np.repeat(
    context_onehot[:, np.newaxis, :],
    num_nodes,
    axis=1
)

X_nodes = np.concatenate(
    [X_nodes, context_expanded],
    axis=2
)

print("Context-aware X_nodes:", X_nodes.shape)
print("X_nodes:", X_nodes.shape)

# =========================
# MODEL
# =========================
model = STGNN(node_feat_dim=11)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

model.train()

# =========================
# TRAIN LOOP
# =========================
EPOCHS = 5
SEQ_LEN = 5

for epoch in range(EPOCHS):

    total_loss = 0

    for i in range(len(X_nodes) - SEQ_LEN):

        x_seq = []
        e_seq = []

        for t in range(i, i + SEQ_LEN):

            x_seq.append(torch.tensor(X_nodes[t], dtype=torch.float))
            e_seq.append(torch.tensor(edge_seq[t], dtype=torch.long))

        optimizer.zero_grad()

        recon = model(x_seq, e_seq)

        target = torch.mean(x_seq[-1], dim=0).unsqueeze(0)

        loss = F.mse_loss(recon, target)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch} Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "stgnn.pth")
print("Model saved")