import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# =========================
# LOAD SCORES
# =========================
scores = np.load("scores.npy")
print("Scores shape:", scores.shape)

# =========================
# LOAD LABELS (CSV)
# =========================
df = pd.read_csv("F:\\Ph.D\\jexp\\data\\SMAP_MSL\\labeled_anomalies.csv")

# -------------------------------------------------
# CASE 1: POINT LABELS (0/1 per timestamp)
# -------------------------------------------------
if "anomaly_sequences" in df.columns:
    point_labels = df["anomaly_sequences"].values

    # convert point labels → window labels
    window_size = 100
    stride = 10

    y_true = []

    for i in range(len(scores)):
        start = i * stride
        end = start + window_size

        window_label = 1 if np.any(point_labels[start:end]) else 0
        y_true.append(window_label)

    y_true = np.array(y_true)

# -------------------------------------------------
# CASE 2: INTERVAL LABELS (start, end)
# -------------------------------------------------
elif "start" in df.columns and "end" in df.columns:
    intervals = list(zip(df["start"], df["end"]))

    y_true = np.zeros(len(scores))

    window_size = 100
    stride = 10

    for i in range(len(scores)):
        win_start = i * stride
        win_end = win_start + window_size

        for (a_start, a_end) in intervals:
            if not (win_end < a_start or win_start > a_end):
                y_true[i] = 1
                break

else:
    raise ValueError("Unknown label format in CSV")

# =========================
# ALIGN SAFETY CHECK
# =========================
min_len = min(len(scores), len(y_true))
scores = scores[:min_len]
y_true = y_true[:min_len]

print("Aligned shapes:", scores.shape, y_true.shape)

# =========================
# THRESHOLDING (ADAPTIVE)
# =========================
window = 50
thresholds = []

for i in range(len(scores)):
    start = max(0, i - window)
    recent = scores[start:i+1]

    mu = np.mean(recent)
    sigma = np.std(recent)

    thresholds.append(mu + 2 * sigma)

thresholds = np.array(thresholds)

y_pred = (scores > thresholds).astype(int)

# =========================
# METRICS
# =========================
print("\n===== ST-GNN EVALUATION =====")

print("Precision:", precision_score(y_true, y_pred))
print("Recall   :", recall_score(y_true, y_pred))
print("F1-score :", f1_score(y_true, y_pred))
print("ROC-AUC  :", roc_auc_score(y_true, scores))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

# =========================
# SAVE RESULTS
# =========================
np.save("y_true.npy", y_true)
np.save("y_pred.npy", y_pred)

print("\nSaved: y_true.npy, y_pred.npy")