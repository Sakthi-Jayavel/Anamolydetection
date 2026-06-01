import numpy as np

windows = np.load("windows.npy")

all_node_features = []

baseline_corr = None

for w, window in enumerate(windows):

    corr = np.corrcoef(window.T)
    corr = np.nan_to_num(corr, nan=0.0)

    # set baseline (first window)
    if baseline_corr is None:
        baseline_corr = corr

    node_features = []

    for i in range(window.shape[1]):

        signal = window[:, i]

        mean = np.mean(signal)
        std = np.std(signal)
        min_v = np.min(signal)
        max_v = np.max(signal)

        x = np.arange(len(signal))
        slope = np.polyfit(x, signal, 1)[0]

        corr_row = corr[i].copy()
        corr_row[i] = 0
        max_corr = np.max(corr_row)

        # NEW: relationship drift feature
        baseline_row = baseline_corr[i]
        rel_drift = np.mean(np.abs(corr_row - baseline_row))

        feats = [
            mean, std, min_v, max_v,
            slope, max_corr, rel_drift
        ]

        node_features.append(feats)

    all_node_features.append(node_features)

X_nodes = np.array(all_node_features)

print("Node features:", X_nodes.shape)

np.save("X_nodes1.npy", X_nodes)