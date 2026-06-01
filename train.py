"""
InTAS Adaptive Trust Pipeline
==============================
Implements: rolling correlations, adaptive threshold, trust drift states
Research hypothesis: Physical relationship degradation causes trust instability
before critical anomaly states emerge.

Author: Research pipeline for InTAS vehicular dataset
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.spatial.distance import euclidean
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# STEP 0 — CONFIGURATION
# ─────────────────────────────────────────────

WINDOW_SIZE = 10   # sliding window size
STEP       = 1    # step size
SIGMA_MULT = 1.5  # T(t) = mu - 1.5 * sigma


# ─────────────────────────────────────────────
# STEP 0.5 — SYNTHETIC InTAS DATA GENERATOR
# (Replace this with your real InTAS CSV loader)
# ─────────────────────────────────────────────

def generate_synthetic_intas(n=300, seed=42):
    """
    Simulates an InTAS-like vehicular trace with:
      - A normal phase
      - A degradation phase (relationship breaks down)
      - An anomaly phase (critical)

    Columns match InTAS fields:
      timestamp, lat, lon, speed_kmh, accel_mps2, trust_score
    """
    rng = np.random.default_rng(seed)
    t   = np.arange(n)

    # --- phase boundaries ---
    normal_end = 180
    degrade_end = 250

    lat  = np.cumsum(rng.normal(0.0001, 0.0002, n)) + 13.08
    lon  = np.cumsum(rng.normal(0.0001, 0.0002, n)) + 80.27

    speed = np.zeros(n)
    accel = np.zeros(n)
    trust = np.zeros(n)

    # normal phase: smooth motion, high trust
    speed[:normal_end]  = 40 + 5 * np.sin(t[:normal_end] / 10) + rng.normal(0, 1, normal_end)
    accel[:normal_end]  = np.gradient(speed[:normal_end]) + rng.normal(0, 0.1, normal_end)
    trust[:normal_end]  = 0.85 + rng.normal(0, 0.04, normal_end)

    # degradation phase: speed noisy, acceleration uncorrelated
    speed[normal_end:degrade_end]  = 40 + rng.normal(0, 8, degrade_end - normal_end)
    accel[normal_end:degrade_end]  = rng.normal(0, 2.5, degrade_end - normal_end)   # breaks physics
    trust[normal_end:degrade_end]  = np.linspace(0.82, 0.55, degrade_end - normal_end) \
                                     + rng.normal(0, 0.05, degrade_end - normal_end)

    # anomaly phase: erratic, low trust
    speed[degrade_end:]  = rng.choice([-5, 80, 0, 60], n - degrade_end, replace=True) \
                           + rng.normal(0, 5, n - degrade_end)
    accel[degrade_end:]  = rng.normal(0, 6, n - degrade_end)
    trust[degrade_end:]  = 0.3 + rng.normal(0, 0.08, n - degrade_end)

    trust = np.clip(trust, 0, 1)

    df = pd.DataFrame({
        "timestamp":   pd.date_range("2024-01-01", periods=n, freq="1s"),
        "lat":         lat,
        "lon":         lon,
        "speed_kmh":   speed,
        "accel_mps2":  accel,
        "trust_score": trust,
    })
    return df


def load_intas(path=None):
    """
    Load real InTAS CSV if path given, else use synthetic data.
    Expected columns: timestamp, lat, lon, speed_kmh, accel_mps2, trust_score
    """
    if path:
        df = pd.read_csv(path, parse_dates=["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df
    return generate_synthetic_intas()


# ─────────────────────────────────────────────
# STEP 1 — GPS DISTANCE
# ─────────────────────────────────────────────

def haversine_km(lat1, lon1, lat2, lon2):
    """Returns distance in km between two GPS points."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi  = np.radians(lat2 - lat1)
    dlam  = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def add_gps_distance(df):
    """Adds gps_dist_km column (distance between consecutive points)."""
    lats = df["lat"].values
    lons = df["lon"].values
    dists = [0.0]  # first row has no predecessor
    for i in range(1, len(df)):
        dists.append(haversine_km(lats[i-1], lons[i-1], lats[i], lons[i]))
    df = df.copy()
    df["gps_dist_km"] = dists
    return df


# ─────────────────────────────────────────────
# STEP 2 — ROLLING CORRELATIONS (STEP 3 in plan)
# ─────────────────────────────────────────────

def rolling_correlations(df, window=WINDOW_SIZE, step=STEP):
    """
    Computes rolling Pearson correlations for:
      - GPS distance ↔ speed   (movement consistency)
      - speed ↔ acceleration   (motion smoothness)

    Returns a new DataFrame aligned to the original index.
    """
    n = len(df)
    corr_gps_speed  = np.full(n, np.nan)
    corr_speed_accel = np.full(n, np.nan)

    for end in range(window, n + 1, step):
        start = end - window
        w = df.iloc[start:end]
        idx = end - 1  # assign to last index of window

        gps   = w["gps_dist_km"].values
        spd   = w["speed_kmh"].values
        acc   = w["accel_mps2"].values

        # Pearson correlation (returns nan if std==0)
        def safe_corr(a, b):
            if np.std(a) < 1e-9 or np.std(b) < 1e-9:
                return np.nan
            return np.corrcoef(a, b)[0, 1]

        corr_gps_speed[idx]   = safe_corr(gps, spd)
        corr_speed_accel[idx] = safe_corr(spd, acc)

    df = df.copy()
    df["corr_gps_speed"]   = corr_gps_speed
    df["corr_speed_accel"] = corr_speed_accel
    return df


# ─────────────────────────────────────────────
# STEP 3 — ADAPTIVE TRUST THRESHOLD (STEP 4 in plan)
# ─────────────────────────────────────────────

def adaptive_threshold(df, window=WINDOW_SIZE, sigma_mult=SIGMA_MULT):
    """
    T(t) = rolling_mean(trust) - sigma_mult * rolling_std(trust)

    Uses a rolling window over trust_score to compute the threshold adaptively.
    """
    trust = df["trust_score"]
    roll_mean = trust.rolling(window=window, min_periods=window).mean()
    roll_std  = trust.rolling(window=window, min_periods=window).std()
    threshold = roll_mean - sigma_mult * roll_std

    df = df.copy()
    df["rolling_mean_trust"] = roll_mean
    df["rolling_std_trust"]  = roll_std
    df["adaptive_threshold"] = threshold
    return df


# ─────────────────────────────────────────────
# STEP 4 — STATE CLASSIFICATION (STEP 5 in plan)
# ─────────────────────────────────────────────

def classify_states(df, sigma_mult=SIGMA_MULT):
    """
    State logic:
      Normal      : trust >= adaptive_threshold
      Transitional: trust in [threshold - 1.5*std, threshold)
      Critical    : trust < threshold - 1.5*std
    """
    states = []
    for _, row in df.iterrows():
        trust = row["trust_score"]
        thr   = row["adaptive_threshold"]
        std   = row["rolling_std_trust"]

        if pd.isna(thr):
            states.append("Normal")
        elif trust >= thr:
            states.append("Normal")
        elif trust >= thr - sigma_mult * std:
            states.append("Transitional")
        else:
            states.append("Critical")

    df = df.copy()
    df["state"] = states
    return df


# ─────────────────────────────────────────────
# STEP 5 — FULL PIPELINE
# ─────────────────────────────────────────────

def run_pipeline(path=None, window=WINDOW_SIZE, step=STEP, sigma_mult=SIGMA_MULT):
    """
    End-to-end pipeline. Returns processed DataFrame.
    """
    print("→ Loading data...")
    df = load_intas(path)

    print("→ Computing GPS distances...")
    df = add_gps_distance(df)

    print("→ Computing rolling correlations...")
    df = rolling_correlations(df, window=window, step=step)

    print("→ Computing adaptive threshold...")
    df = adaptive_threshold(df, window=window, sigma_mult=sigma_mult)

    print("→ Classifying states...")
    df = classify_states(df, sigma_mult=sigma_mult)

    print(f"✓ Pipeline complete. Shape: {df.shape}")
    return df


# ─────────────────────────────────────────────
# STEP 6 — PLOTS
# ─────────────────────────────────────────────

STATE_COLORS = {
    "Normal":       "#2ecc71",
    "Transitional": "#f39c12",
    "Critical":     "#e74c3c",
}

def plot_results(df, save_path="intas_results.png"):
    """
    3-panel research plot:
      Plot 1: Trust vs Adaptive Threshold  (with state background)
      Plot 2: GPS↔Speed correlation over time
      Plot 3: Speed↔Acceleration correlation over time
    """
    fig = plt.figure(figsize=(14, 10), facecolor="#0f1117")
    gs  = gridspec.GridSpec(3, 1, figure=fig, hspace=0.45)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    t = df["timestamp"]

    # ── shared state background helper ──────────────────────────
    def draw_state_bg(ax):
        prev_state = None
        x_start = None
        for i, row in df.iterrows():
            s = row["state"]
            if s != prev_state:
                if prev_state is not None:
                    ax.axvspan(x_start, t[i], alpha=0.07,
                               color=STATE_COLORS[prev_state])
                x_start = t[i]
                prev_state = s
        if prev_state is not None:
            ax.axvspan(x_start, t.iloc[-1], alpha=0.07,
                       color=STATE_COLORS[prev_state])

    for ax in [ax1, ax2, ax3]:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#aaa", labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        ax.xaxis.label.set_color("#aaa")
        ax.yaxis.label.set_color("#aaa")
        ax.title.set_color("#e6edf3")

    # ── Plot 1: Trust vs Threshold ───────────────────────────────
    draw_state_bg(ax1)
    ax1.plot(t, df["trust_score"], color="#58a6ff", lw=1.4, label="Trust score", zorder=3)
    ax1.plot(t, df["adaptive_threshold"], color="#f0883e", lw=1.2,
             linestyle="--", label=f"Adaptive threshold (μ − {SIGMA_MULT}σ)", zorder=3)
    ax1.fill_between(t, df["trust_score"], df["adaptive_threshold"],
                     where=df["trust_score"] < df["adaptive_threshold"],
                     alpha=0.25, color="#e74c3c", label="Below threshold", zorder=2)

    # state legend patches
    from matplotlib.patches import Patch
    legend_patches = [Patch(color=v, alpha=0.5, label=k)
                      for k, v in STATE_COLORS.items()]
    ax1.legend(handles=[
        plt.Line2D([], [], color="#58a6ff", lw=1.5, label="Trust score"),
        plt.Line2D([], [], color="#f0883e", lw=1.2, ls="--",
                   label=f"Adaptive threshold"),
    ] + legend_patches, fontsize=8, loc="lower left",
               facecolor="#1c2128", edgecolor="#30363d", labelcolor="#ccc")
    ax1.set_title("Plot 1 — Trust Score vs Adaptive Threshold", fontsize=11, pad=8)
    ax1.set_ylabel("Trust")
    ax1.set_ylim(0, 1.05)

    # ── Plot 2: GPS↔Speed correlation ───────────────────────────
    draw_state_bg(ax2)
    ax2.plot(t, df["corr_gps_speed"], color="#3fb950", lw=1.3, label="corr(GPS dist, speed)")
    ax2.axhline(0, color="#555", lw=0.8, ls=":")
    ax2.set_title("Plot 2 — GPS Distance ↔ Speed Correlation (movement consistency)", fontsize=11, pad=8)
    ax2.set_ylabel("Pearson r")
    ax2.set_ylim(-1.1, 1.1)
    ax2.legend(fontsize=8, facecolor="#1c2128", edgecolor="#30363d", labelcolor="#ccc")

    # ── Plot 3: Speed↔Accel correlation ─────────────────────────
    draw_state_bg(ax3)
    ax3.plot(t, df["corr_speed_accel"], color="#d2a8ff", lw=1.3, label="corr(speed, accel)")
    ax3.axhline(0, color="#555", lw=0.8, ls=":")
    ax3.set_title("Plot 3 — Speed ↔ Acceleration Correlation (motion smoothness)", fontsize=11, pad=8)
    ax3.set_ylabel("Pearson r")
    ax3.set_xlabel("Time")
    ax3.set_ylim(-1.1, 1.1)
    ax3.legend(fontsize=8, facecolor="#1c2128", edgecolor="#30363d", labelcolor="#ccc")

    for ax in [ax1, ax2]:
        ax.set_xticklabels([])

    plt.suptitle(
        "InTAS — Adaptive Trust Pipeline\n"
        "Hypothesis: Physical relationship degradation → trust instability → critical states",
        fontsize=12, color="#e6edf3", y=0.98
    )
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    print(f"✓ Plot saved → {save_path}")
    plt.show()


# ─────────────────────────────────────────────
# STEP 7 — EXPORT RESEARCH TABLE
# ─────────────────────────────────────────────

def export_research_table(df, save_path="intas_research_table.csv"):
    """
    Exports the clean research dataset:
    | time | corr_gps_speed | corr_speed_accel | trust | adaptive_threshold | state |
    """
    out = df[[
        "timestamp", "corr_gps_speed", "corr_speed_accel",
        "trust_score", "adaptive_threshold", "state"
    ]].copy()
    out.columns = ["time", "corr_gps_speed", "corr_speed_accel",
                   "trust", "adaptive_threshold", "state"]
    out = out.round(4)
    out.to_csv(save_path, index=False)
    print(f"✓ Research table saved → {save_path}")
    print("\nFirst 15 rows:")
    print(out.head(15).to_string(index=False))
    print("\nState distribution:")
    print(out["state"].value_counts().to_string())
    return out


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # ── Run pipeline ────────────────────────────────────────────
    # To use real InTAS data: run_pipeline(path="your_intas.csv")
    df = run_pipeline()

    # ── Preview ─────────────────────────────────────────────────
    print("\n--- Sample output ---")
    print(df[["timestamp", "speed_kmh", "accel_mps2", "trust_score",
              "corr_gps_speed", "corr_speed_accel",
              "adaptive_threshold", "state"]].iloc[5:20].to_string(index=False))

    # ── Plots ────────────────────────────────────────────────────
    plot_results(df, save_path="intas_results.png")

    # ── Export research table ────────────────────────────────────
    table = export_research_table(df, save_path="intas_research_table.csv")