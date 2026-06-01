import numpy as np
import pandas as pd
import ast

# =========================
# CONFIG (MUST MATCH STEP 1)
# =========================
WINDOW_SIZE = 100
STRIDE = 50

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(r"F:\Ph.D\jexp\data\SMAP_MSL\labeled_anomalies.csv")
scores = np.load("scores.npy")

num_windows = len(scores)

# =========================
# STEP 1: BUILD GLOBAL TIME RANGE
# =========================
max_time = (num_windows * STRIDE) + WINDOW_SIZE
time_mask = np.zeros(max_time, dtype=np.float32)

# =========================
# STEP 2: FILL ANOMALY MASK
# =========================
for seq in df["anomaly_sequences"]:
    try:
        seq_list = ast.literal_eval(seq)
    except:
        continue

    for start, end in seq_list:

        # sanitize
        if end <= start:
            continue

        start = max(0, int(start))
        end = min(max_time, int(end))

        time_mask[start:end] = 1.0

# =========================
# STEP 3: WINDOW PROJECTION
# =========================
y_true = np.zeros(num_windows, dtype=np.float32)

for i in range(num_windows):

    win_start = i * STRIDE
    win_end = win_start + WINDOW_SIZE

    window_segment = time_mask[win_start:win_end]

    anomaly_ratio = np.mean(window_segment)

    # =========================
    # FINAL LABELING RULE
    # =========================
    if anomaly_ratio >= 0.8:
       y_true[i] = 1
    elif anomaly_ratio <= 0.2:
       y_true[i] = 0
    else:
      continue  # ignore ambiguous windows

# =========================
# STEP 4: STATS CHECK
# =========================
print("\n━━━ LABEL ALIGNMENT RESULTS ━━━")
print("Total windows:", num_windows)
print("Anomaly windows:", np.sum(y_true))
print("Anomaly %:", np.mean(y_true) * 100)

# =========================
# SAVE
# =========================
np.save("labels_aligned_fixed1.npy", y_true)

print("\nSaved: labels_aligned_fixed1.npy")

context_labels = np.load("context_labels.npy")

