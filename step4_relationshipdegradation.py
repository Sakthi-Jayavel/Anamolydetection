import numpy as np

# =========================
# LOAD DATA
# =========================
X_adj = np.load("X_adj1.npy")      # shape: (windows, nodes, nodes)
contexts = np.load("context_labels.npy")

print("Adjacency shape:", X_adj.shape)
print("Contexts shape :", contexts.shape)

num_windows = len(X_adj)

# =========================
# LEARN NORMAL GRAPH
# FOR EACH CONTEXT
# =========================
context_graphs = {}

for c in np.unique(contexts):

    idx = np.where(contexts == c)[0]

    mean_graph = np.mean(X_adj[idx], axis=0)

    context_graphs[c] = mean_graph

    print(f"Context {c}: {len(idx)} windows")

# =========================
# RELATIONSHIP DEGRADATION
# =========================
scores = np.zeros(num_windows)

for i in range(num_windows):

    c = contexts[i]

    normal_graph = context_graphs[c]

    current_graph = X_adj[i]

    degradation = np.mean(
        np.abs(current_graph - normal_graph)
    )

    scores[i] = degradation

# =========================
# SAVE
# =========================
np.save("relationship_scores.npy", scores)

print("\nRelationship scores saved")
print("Min :", scores.min())
print("Max :", scores.max())
print("Mean:", scores.mean())