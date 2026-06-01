import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import joblib

# =========================
# LOAD DATA
# =========================
X = np.load("windows.npy")

print("Original shape:", X.shape)  # (841, 100, 25)

# =========================
# STEP 1: FLATTEN WINDOWS
# =========================
# Convert (windows, time, features) → (windows, features_flat)

num_windows = X.shape[0]
X_flat = X.reshape(num_windows, -1)

print("Flattened shape:", X_flat.shape)

# =========================
# STEP 2: NORMALIZATION
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_flat)

# =========================
# STEP 3: CONTEXT DISCOVERY
# =========================
n_contexts = 4

kmeans = KMeans(
    n_clusters=n_contexts,
    random_state=42,
    n_init=10
)

context_labels = kmeans.fit_predict(X_scaled)

# =========================
# STEP 4: RESULTS
# =========================
print("\n===== CONTEXT DISCOVERY RESULTS =====")
print("Total windows:", num_windows)
print("Contexts:", np.unique(context_labels))

for c in np.unique(context_labels):
    count = np.sum(context_labels == c)
    print(f"Context {c}: {count} windows ({count/num_windows*100:.2f}%)")

# =========================
# STEP 5: SAVE
# =========================
np.save("context_labels.npy", context_labels)
joblib.dump(kmeans, "context_kmeans.pkl")
joblib.dump(scaler, "context_scaler.pkl")

print("\nSaved context labels and models")