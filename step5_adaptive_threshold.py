import numpy as np

# =========================
# LOAD RELATIONSHIP SCORES
# =========================
scores = np.load("relationship_scores.npy")

print("Scores shape:", scores.shape)

# =========================
# ADAPTIVE THRESHOLD
# θ = μ + 2σ
# =========================
mean_score = np.mean(scores)
std_score = np.std(scores)

threshold = mean_score + 2 * std_score

print("\n===== ADAPTIVE THRESHOLD =====")
print("Mean      :", mean_score)
print("Std       :", std_score)
print("Threshold :", threshold)

# =========================
# ANOMALY PREDICTIONS
# =========================
predictions = (scores > threshold).astype(int)

print("\n===== RESULTS =====")
print("Normal windows :", np.sum(predictions == 0))
print("Anomaly windows:", np.sum(predictions == 1))

# =========================
# SAVE
# =========================
np.save("adaptive_threshold.npy", np.array([threshold]))
np.save("anomaly_predictions.npy", predictions)

print("\nSaved:")
print("adaptive_threshold.npy")
print("anomaly_predictions.npy")