# This script is used to test the sample generation process for the test set. It loads the test data, applies the same windowing and labeling process as the training data, and


import numpy as np

anomalies = [
    (2149, 2349),
    (3539, 3779),
    (4536, 4844)
]

WINDOW = 100
STRIDE = 10

labels = []
x_test= np.load("F:\\Ph.D\\jexp\\data\\SMAP_MSL\\data\\data\\test\\P-1.npy")

for start in range(0, len(x_test)-WINDOW+1, STRIDE):

    end = start + WINDOW

    label = 0

    for a_start, a_end in anomalies:

        overlap = max(
            0,
            min(end, a_end) - max(start, a_start)
        )

        if overlap > 0:
            label = 1
            break

    labels.append(label)

labels = np.array(labels)

print(np.unique(labels, return_counts=True))
print("Anomaly windows:", labels.sum())

# Now we will create graph representations for each window in the test set, similar to what we did for the training set.
print("=================================")  
graphs = []

for start in range(0, len(x_test)-WINDOW+1, STRIDE):

    window = x_test[start:start+WINDOW]

    corr = np.corrcoef(window.T)
    corr = np.nan_to_num(corr, nan=0.0)

    node_features = []

    for sensor in range(window.shape[1]):

        sig = window[:, sensor]

        node_features.append([
            np.mean(sig),
            np.std(sig),
            np.min(sig),
            np.max(sig)
        ])

    node_features = np.array(node_features)

    graphs.append({
        "node_features": node_features,
        "adjacency": corr
    })

print("Graphs:", len(graphs))
print("Node feature shape:", graphs[0]["node_features"].shape)
print("Adjacency shape:", graphs[0]["adjacency"].shape)

# Finally, we will save the test graph dataset in the same format as the training dataset for later use in model evaluation.
X_nodes = []
X_adj = []

for graph in graphs:
    X_nodes.append(graph["node_features"])
    X_adj.append(graph["adjacency"])

X_nodes = np.array(X_nodes)
X_adj = np.array(X_adj)
y = labels

print("X_nodes shape:", X_nodes.shape)

X_A = X_nodes.reshape(X_nodes.shape[0], -1)

print("X_A shape:", X_A.shape)
print(X_adj.shape)
print(y.shape)

np.savez(
    "P1_graph_dataset.npz",
    X_nodes=X_nodes,
    X_adj=X_adj,
    y=y
)
print(np.bincount(y))


# Now we will extract relationship features from the adjacency matrices for the test set, similar to what we did for the training set. These features can be used for additional analysis or as input to a model.
import numpy as np

def extract_relationship_features(adj):
    """
    adj : adjacency matrix (N x N)
    """

    # remove diagonal
    mask = ~np.eye(adj.shape[0], dtype=bool)
    edges = adj[mask]

    features = [
        np.mean(edges),              # mean relationship strength
        np.std(edges),               # relationship variability
        np.max(edges),               # strongest relationship
        np.min(edges),               # weakest relationship
        np.sum(np.abs(edges) > 0.7), # strong edge count
        np.sum(np.abs(edges) > 0.5), # moderate edge count
    ]

    return np.array(features)


relationship_features = np.array([
    extract_relationship_features(adj)
    for adj in X_adj
])

print("Relationship Features Shape:")
print(relationship_features.shape)

# Now we will extract node features from the node feature matrices for the test set, similar to what we did for the training set. These features can be used for additional analysis or as input to a model.
print("=================================")
print("Baseline withNode features relationship")
# =====================================================
# ABLATION STUDY
# =====================================================

print("=================================")
print("ABLATION STUDY")

print("Original Node Tensor Shape:")
print(X_nodes.shape)



#Ablation A: Using only node features without relationship features
X_A = node_features
y = labels
print("node_features shape =", node_features.shape)
print("X_nodes shape =", X_nodes.shape)
X_A = X_nodes.reshape(X_nodes.shape[0], -1)

print(X_A.shape)

#Ablation B: Using only relationship features with node features

X_B = np.concatenate(
    [X_A, relationship_features],
    axis=1
)

print(X_B.shape)

# =====================================================
# MODEL EVALUATION
# =====================================================

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

def evaluate_model(X, y, title):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    clf.fit(X_train, y_train)

    pred = clf.predict(X_test)

    print("\n" + "="*50)
    print(title)
    print("="*50)

    print("Accuracy :", accuracy_score(y_test, pred))
    print("Precision:", precision_score(y_test, pred))
    print("Recall   :", recall_score(y_test, pred))
    print("F1       :", f1_score(y_test, pred))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, pred))


# =====================================================
# EXPERIMENT A
# =====================================================

evaluate_model(
    X_A,
    labels,
    "WITHOUT RELATIONSHIPS"
)

# =====================================================
# EXPERIMENT B
# =====================================================

evaluate_model(
    X_B,
    labels,
    "WITH RELATIONSHIPS"
)