import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =========================
# LOAD DATA
# =========================
y_true = np.load("labels_aligned_fixed1.npy")
y_pred = np.load("anomaly_predictions.npy")

print("Ground truth:", y_true.shape)
print("Predictions :", y_pred.shape)

# =========================
# METRICS
# =========================
precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(y_true, y_pred)

# =========================
# OUTPUT
# =========================
print("\n===== RELATIONSHIP-DEGRADATION EVALUATION =====")

print("Precision :", precision)
print("Recall    :", recall)
print("F1-score  :", f1)

print("\nConfusion Matrix:")
print(cm)