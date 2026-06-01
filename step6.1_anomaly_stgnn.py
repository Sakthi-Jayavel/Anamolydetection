import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score
import torch
from step4one_stgnn import STGNN

# =========================
# LOAD
# =========================
X_nodes = np.load("X_nodes1.npy")
edge_seq = torch.load("edge_sequence.pt", map_location="cpu", weights_only=False)

model = STGNN(node_feat_dim=7)
model.load_state_dict(torch.load("stgnn.pth"))
model.eval()

SEQ_LEN = 5
scores = []

with torch.no_grad():

    for i in range(len(X_nodes) - SEQ_LEN):

        x_seq = []
        e_seq = []

        for t in range(i, i + SEQ_LEN):

            x_seq.append(torch.tensor(X_nodes[t], dtype=torch.float))
            e_seq.append(torch.tensor(edge_seq[t], dtype=torch.long))

        recon = model(x_seq, e_seq)

        target = torch.mean(x_seq[-1], dim=0)

        error = torch.mean((recon - target) ** 2).item()

        scores.append(error)

scores = np.array(scores)
import numpy as np
import pandas as pd

df = pd.read_csv("F:\\Ph.D\\jexp\\data\\SMAP_MSL\\labeled_anomalies.csv")

# CASE 1: if label column exists
y_true = df["anomaly_sequences"].values

# CASE 2: if only one column exists
# y_true = df.iloc[:, -1].values

print("Labels loaded:", y_true.shape)

print("Scores:", scores.shape)
np.save("scores.npy", scores)
print("Saved scores.npy successfully")
np.save("labels.npy", y_true)



# =========================
# ADAPTIVE THRESHOLD
# =========================
window = 50
thresholds = []

for p in [80, 85, 90, 95]:
    threshold = np.percentile(scores, p)
    y_pred = (scores > threshold).astype(int)

    print(p,
          f1_score(y_true, y_pred),
          recall_score(y_true, y_pred),
          precision_score(y_true, y_pred))

thresholds = np.array(thresholds)

anomalies = scores > thresholds

print("Anomalies detected:", np.sum(anomalies))