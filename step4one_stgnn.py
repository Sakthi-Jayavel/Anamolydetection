import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

# =========================
# SPATIAL ENCODER (GAT)
# =========================
class SpatialGAT(nn.Module):
    def __init__(self, in_dim, hidden=32, out_dim=16):
        super().__init__()
        self.gat1 = GATConv(in_dim, hidden, heads=4, concat=True)
        self.gat2 = GATConv(hidden * 4, out_dim, heads=1, concat=False)

    def forward(self, x, edge_index):
        x = F.relu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index)
        return x


# =========================
# TEMPORAL MODEL (GRU)
# =========================
class TemporalGRU(nn.Module):
    def __init__(self, input_dim=16, hidden=32):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, hidden)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


# =========================
# FULL ST-GNN MODEL
# =========================
class STGNN(nn.Module):
    def __init__(self, node_feat_dim=7):
        super().__init__()

        self.spatial = SpatialGAT(node_feat_dim, 32, 16)
        self.temporal = TemporalGRU(16, 32)

        self.decoder = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, node_feat_dim)
        )

    def forward(self, x_seq, edge_seq):

        spatial_embeddings = []

        # process each timestep
        for t in range(len(x_seq)):

            x = x_seq[t]
            edge_index = edge_seq[t]

            z = self.spatial(x, edge_index)

            # global pooling (mean over nodes)
            z = torch.mean(z, dim=0)

            spatial_embeddings.append(z)

        spatial_embeddings = torch.stack(spatial_embeddings).unsqueeze(0)

        temporal_out = self.temporal(spatial_embeddings)

        recon = self.decoder(temporal_out)

        return recon