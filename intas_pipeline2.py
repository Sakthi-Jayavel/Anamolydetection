"""
InTAS Dual-Phase Adaptive Trust Pipeline
==========================================
Dataset : VeReMi NextGen — https://zenodo.org/records/19665762

KEY INSIGHT (VeReMi NextGen structure):
  Each JSON file = ONE receiver vehicle's log.
  The 'sender' field = pseudonym of broadcasting vehicle (changes frequently).
  Correct grouping unit = FILENAME (receiver vehicle), not sender.

  1165 files = 1165 receiver vehicles.
  Each receiver logs ~250 messages from many different senders.
  We treat each receiver's full log as one time series.

Architecture
────────────
PHASE 1 — Baseline Learning (first BASELINE_RATIO of each receiver's messages)
  • Compute rolling corr_pos_speed and corr_speed_accel (vectorised)
  • Fit per-receiver μ and σ of weighted trust
  • Compute entropy of corr_pos_speed → derive starting window size W
  • Fix threshold T = μ − SIGMA_MULT * σ  ← FROZEN for Phase 2

PHASE 2 — Adaptive Detection (remaining messages per receiver)
  • Roll correlations using dynamic window W(t) = f(live entropy)
  • Trust = 0.7 * |corr_pos_speed| + 0.3 * |corr_speed_accel|
  • Compare against FROZEN threshold
  • Classify: Normal / Transitional / Critical
"""

import os, json, zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

BASELINE_RATIO = 0.20   # first 20% of each receiver's messages → Phase 1
SIGMA_MULT     = 1.5    # T = μ − SIGMA_MULT * σ
W_MIN          = 5      # min window (high entropy / chaotic)
W_MAX          = 30     # max window (low entropy / stable)
W_POS_SPEED    = 0.7    # weight: position↔speed (primary signal)
W_SPD_ACCEL    = 0.3    # weight: speed↔accel


# ═══════════════════════════════════════════════════════════════
# SECTION 0 — DATA LOADING  (group by FILE = receiver vehicle)
# ═══════════════════════════════════════════════════════════════

def load_intas_json(folder=None, zip_path=None, max_files=None):
    """
    Load VeReMi NextGen receiver log JSONs.

    Grouping key = 'receiver' (filename, without extension).
    Each file is one receiver vehicle's complete message log.

    Columns returned:
      timestamp  — simulation seconds (rcvTime / 1000)
      receiver   — receiver vehicle ID (filename)
      sender     — sender pseudonym (changes — kept for reference only)
      x, y       — projected metres
      speed      — m/s
      accel      — m/s²
      heading    — degrees
      attacker   — 0 in raw logs; fix with apply_ground_truth()
    """
    all_dfs = []

    def parse_file(data, receiver_id):
        msgs = data if isinstance(data, list) else \
               data.get("messages", data.get("receivedMessages", [data])) \
               if isinstance(data, dict) else []
        rows = []
        for msg in msgs:
            try:
                t   = float(msg.get("rcvTime", msg.get("time", msg.get("timestamp", 0)))) / 1000.0
                pos = msg.get("pos", msg.get("position", {}))
                if isinstance(pos, dict):
                    x = float(pos.get("x", pos.get("lon", 0)))
                    y = float(pos.get("y", pos.get("lat", 0)))
                elif isinstance(pos, (list, tuple)) and len(pos) >= 2:
                    x, y = float(pos[0]), float(pos[1])
                else:
                    x, y = 0.0, 0.0
                rows.append({
                    "timestamp": t,
                    "receiver":  receiver_id,
                    "sender":    str(msg.get("sender", msg.get("senderId", ""))),
                    "x": x, "y": y,
                    "speed":    float(msg.get("speed",   msg.get("velocity",     0))),
                    "accel":    float(msg.get("accel",   msg.get("acceleration", 0))),
                    "heading":  float(msg.get("heading", 0)),
                    "attacker": int(msg.get("attacker", 0)),
                })
            except (KeyError, TypeError, ValueError):
                continue
        return rows

    if folder:
        files = sorted([f for f in os.listdir(folder) if f.endswith(".json")])
        if max_files: files = files[:max_files]
        print(f"→ Loading {len(files)} receiver JSON files from:\n  {folder}")
        for fname in files:
            receiver_id = os.path.splitext(fname)[0]
            with open(os.path.join(folder, fname), "r") as f:
                try:
                    rows = parse_file(json.load(f), receiver_id)
                    if rows: all_dfs.append(pd.DataFrame(rows))
                except json.JSONDecodeError as e:
                    print(f"  ⚠ Skipping {fname}: {e}")

    elif zip_path:
        print(f"→ Loading from ZIP: {zip_path}")
        with zipfile.ZipFile(zip_path, "r") as z:
            names = sorted([n for n in z.namelist() if n.endswith(".json")])
            if max_files: names = names[:max_files]
            for name in names:
                receiver_id = os.path.splitext(os.path.basename(name))[0]
                with z.open(name) as f:
                    try:
                        rows = parse_file(json.load(f), receiver_id)
                        if rows: all_dfs.append(pd.DataFrame(rows))
                    except json.JSONDecodeError as e:
                        print(f"  ⚠ Skipping {name}: {e}")
    else:
        raise ValueError("Provide folder= or zip_path=")

    if not all_dfs:
        raise ValueError("No records loaded. Check JSON structure.")

    df = pd.concat(all_dfs, ignore_index=True)
    df = df.sort_values(["receiver", "timestamp"]).reset_index(drop=True)

    n_recv = df["receiver"].nunique()
    msgs_per_recv = len(df) / n_recv
    print(f"✓ Loaded {len(df):,} messages from {n_recv} receivers "
          f"(avg {msgs_per_recv:.0f} msgs/receiver)")
    print(f"  Attacker messages: {df['attacker'].sum():,} / {len(df):,} "
          f"({100*df['attacker'].mean():.1f}%)")

    # Sanity check — show one receiver's message count
    sample_recv = df["receiver"].iloc[0]
    sample_n    = len(df[df["receiver"] == sample_recv])
    print(f"  Sample receiver '{sample_recv}': {sample_n} messages")
    return df


def apply_ground_truth(df, gt_path):
    """Label attacker=1 for senders that appear in the ground truth JSON."""
    with open(gt_path, "r") as f:
        gt = json.load(f)
    attacker_ids = set()
    def extract(obj):
        if isinstance(obj, list):
            for i in obj: extract(i)
        elif isinstance(obj, dict):
            for k in ("sender","senderId","nodeId","id","vehicle","misbehavingNode"):
                if k in obj: attacker_ids.add(str(obj[k]))
            for v in obj.values():
                if isinstance(v, (list, dict)): extract(v)
    extract(gt)
    if not attacker_ids:
        print("  ⚠ No attacker IDs found. Call peek_ground_truth() to inspect file.")
    else:
        df = df.copy()
        df["attacker"] = df["sender"].apply(lambda s: 1 if str(s) in attacker_ids else 0)
        print(f"  ✓ Attacker messages: {df['attacker'].sum():,} ({100*df['attacker'].mean():.1f}%)")
    return df


def peek_ground_truth(gt_path, n=5):
    with open(gt_path, "r") as f: gt = json.load(f)
    print(f"Type: {type(gt)}")
    if isinstance(gt, list):
        print(f"Length: {len(gt)}\nFirst {n}:"); [print(" ", x) for x in gt[:n]]
    elif isinstance(gt, dict):
        print(f"Keys: {list(gt.keys())}")
        for k, v in list(gt.items())[:n]:
            print(f"  {k}: {v[:3] if isinstance(v,list) else v}")


# ═══════════════════════════════════════════════════════════════
# SECTION 1 — PRIMITIVES  (vectorised)
# ═══════════════════════════════════════════════════════════════

def add_distance(df):
    """Euclidean distance between consecutive messages per RECEIVER (metres)."""
    df = df.copy()
    df["pos_dist"] = 0.0
    for recv, grp in df.groupby("receiver"):
        idx = grp.index
        dx  = np.diff(grp["x"].values)
        dy  = np.diff(grp["y"].values)
        df.loc[idx[1:], "pos_dist"] = np.sqrt(dx**2 + dy**2)
    return df


def rolling_corr_vectorised(a, b, w):
    """
    Fast rolling Pearson correlation using pandas (fully vectorised).
    Returns array of length len(a), NaN for the first w-1 positions.
    """
    s_a = pd.Series(a)
    s_b = pd.Series(b)
    return s_a.rolling(w, min_periods=w).corr(s_b).values


def shannon_entropy(values, bins=10):
    """Normalised Shannon entropy: 0 = predictable, 1 = chaotic."""
    v = np.asarray(values)
    v = v[~np.isnan(v)]
    if len(v) < 2: return 0.5
    counts, _ = np.histogram(v, bins=bins)
    counts = counts[counts > 0].astype(float)
    probs  = counts / counts.sum()
    H      = -np.sum(probs * np.log2(probs))
    H_max  = np.log2(bins)
    return float(H / H_max) if H_max > 0 else 0.5


def entropy_to_window(ent, w_min=W_MIN, w_max=W_MAX):
    """High entropy → small window (react fast). Low entropy → large window (stable)."""
    return int(round(w_max - (w_max - w_min) * np.clip(ent, 0, 1)))


# ═══════════════════════════════════════════════════════════════
# SECTION 2 — PHASE 1: BASELINE LEARNING  (vectorised)
# ═══════════════════════════════════════════════════════════════

def learn_baselines(df, baseline_ratio=BASELINE_RATIO,
                    sigma_mult=SIGMA_MULT, w_min=W_MIN, w_max=W_MAX):
    """
    Per-receiver baseline learning using the first `baseline_ratio` of messages.
    Uses vectorised rolling correlation — fast even for 1165 receivers.

    Returns
    -------
    baselines : dict[receiver_id] → {mu, sigma, threshold, window_size, entropy}
    df        : with 'phase' column  (0 = baseline, 1 = detection)
    """
    df = df.copy()
    df["phase"] = 1
    baselines   = {}

    for recv, grp in df.groupby("receiver"):
        n      = len(grp)
        n_base = max(w_min * 2, int(n * baseline_ratio))  # at least 2×W_MIN rows
        n_base = min(n_base, n - 1)                        # leave at least 1 detection row

        base_idx = grp.index[:n_base]
        df.loc[base_idx, "phase"] = 0

        pos = grp["pos_dist"].values[:n_base]
        spd = grp["speed"].values[:n_base]
        acc = grp["accel"].values[:n_base]

        # vectorised rolling corr over baseline portion
        c_ps = rolling_corr_vectorised(pos, spd, w_min)
        c_sa = rolling_corr_vectorised(spd, acc, w_min)

        # drop NaNs (warm-up rows)
        valid = ~(np.isnan(c_ps) | np.isnan(c_sa))
        c_ps_v, c_sa_v = c_ps[valid], c_sa[valid]

        if len(c_ps_v) < 3:
            # truly not enough data — keep fallback but warn
            baselines[recv] = {"mu":0.5,"sigma":0.15,"threshold":0.275,
                                "window_size":w_min,"entropy":0.5,"fallback":True}
            continue

        trust_base = W_POS_SPEED * np.abs(c_ps_v) + W_SPD_ACCEL * np.abs(c_sa_v)
        mu    = float(np.nanmean(trust_base))
        sigma = float(np.nanstd(trust_base))
        sigma = max(sigma, 0.01)

        ent  = shannon_entropy(c_ps_v)
        w    = entropy_to_window(ent, w_min, w_max)

        baselines[recv] = {
            "mu":          mu,
            "sigma":       sigma,
            "threshold":   mu - sigma_mult * sigma,
            "window_size": w,
            "entropy":     ent,
            "fallback":    False,
        }

    # Summary
    bl_df     = pd.DataFrame(baselines).T
    fallbacks = bl_df["fallback"].sum()
    good      = bl_df[~bl_df["fallback"]]

    print(f"  Receivers with real baselines: {len(good):,} / {len(bl_df):,}  "
          f"(fallbacks: {int(fallbacks)})")
    print(f"  Baseline rows: {(df['phase']==0).sum():,}  |  "
          f"Detection rows: {(df['phase']==1).sum():,}")
    if len(good):
        print("\n  Baseline summary (real baselines only):")
        print(good[["mu","sigma","threshold","window_size","entropy"]]
              .astype(float).describe().round(3).to_string())
    print()
    return baselines, df


# ═══════════════════════════════════════════════════════════════
# SECTION 3 — PHASE 2: ADAPTIVE DETECTION  (vectorised)
# ═══════════════════════════════════════════════════════════════

def run_detection(df, baselines, w_min=W_MIN, w_max=W_MAX, sigma_mult=SIGMA_MULT):
    """
    Per-receiver detection using frozen threshold + dynamic window.
    Fully vectorised: computes rolling corr at multiple window sizes,
    then selects the right one per row based on live entropy.
    """
    df = df.copy()
    for col in ["corr_pos_speed","corr_speed_accel","trust_score",
                "adaptive_threshold","live_entropy","live_window","state"]:
        df[col] = np.nan
    df["state"] = "Normal"

    ENTROPY_WINDOW = 20  # how many recent corr values to measure live entropy from

    for recv, grp in df.groupby("receiver"):
        bl  = baselines.get(recv, {"mu":0.5,"sigma":0.15,"threshold":0.275,
                                    "window_size":w_min,"entropy":0.5,"fallback":True})
        thr    = bl["threshold"]
        sigma  = bl["sigma"]
        w_init = bl["window_size"]

        idx    = grp.index
        pos    = grp["pos_dist"].values
        spd    = grp["speed"].values
        acc    = grp["accel"].values
        phases = df.loc[idx, "phase"].values

        # Pre-compute rolling corr at W_MIN and W_MAX (two anchors)
        c_ps_min = rolling_corr_vectorised(pos, spd, w_min)
        c_sa_min = rolling_corr_vectorised(spd, acc, w_min)
        c_ps_max = rolling_corr_vectorised(pos, spd, w_max)
        c_sa_max = rolling_corr_vectorised(spd, acc, w_max)

        det_mask = (phases == 1)
        det_positions = np.where(det_mask)[0]

        # Track recent corr_ps for live entropy
        recent_cps = list(c_ps_min[~np.isnan(c_ps_min[:det_positions[0]])][-ENTROPY_WINDOW:]) \
                     if len(det_positions) > 0 else []

        for i in det_positions:
            gi = idx[i]

            # Live entropy from recent history → dynamic window
            if len(recent_cps) >= 5:
                live_ent = shannon_entropy(recent_cps[-ENTROPY_WINDOW:])
                w        = entropy_to_window(live_ent, w_min, w_max)
            else:
                live_ent = bl["entropy"]
                w        = w_init

            # Interpolate between min and max window corr values
            alpha = (w - w_min) / max(w_max - w_min, 1)   # 0 = W_MIN, 1 = W_MAX
            c_ps  = (1 - alpha) * (c_ps_min[i] if not np.isnan(c_ps_min[i]) else 0) \
                  +       alpha  * (c_ps_max[i] if not np.isnan(c_ps_max[i]) else 0)
            c_sa  = (1 - alpha) * (c_sa_min[i] if not np.isnan(c_sa_min[i]) else 0) \
                  +       alpha  * (c_sa_max[i] if not np.isnan(c_sa_max[i]) else 0)

            recent_cps.append(float(c_ps))

            trust = W_POS_SPEED * abs(c_ps) + W_SPD_ACCEL * abs(c_sa)

            if trust >= thr:
                state = "Normal"
            elif trust >= thr - sigma_mult * sigma:
                state = "Transitional"
            else:
                state = "Critical"

            df.at[gi, "corr_pos_speed"]    = c_ps
            df.at[gi, "corr_speed_accel"]  = c_sa
            df.at[gi, "trust_score"]       = trust
            df.at[gi, "adaptive_threshold"]= thr
            df.at[gi, "live_entropy"]      = live_ent
            df.at[gi, "live_window"]       = w
            df.at[gi, "state"]             = state

    return df


# ═══════════════════════════════════════════════════════════════
# FULL PIPELINE
# ═══════════════════════════════════════════════════════════════

def run_pipeline(df, baseline_ratio=BASELINE_RATIO, sigma_mult=SIGMA_MULT,
                 w_min=W_MIN, w_max=W_MAX):
    print("\n━━━ PHASE 1: Baseline Learning ━━━")
    df = add_distance(df)
    baselines, df = learn_baselines(df, baseline_ratio, sigma_mult, w_min, w_max)

    print("━━━ PHASE 2: Adaptive Detection ━━━")
    df = run_detection(df, baselines, w_min, w_max, sigma_mult)

    det = df[df["phase"] == 1]
    print(f"\n✓ Pipeline complete — Detection rows: {len(det):,}")
    print("\nState distribution:")
    print(det["state"].value_counts().to_string())
    print("\nLive window stats:")
    print(det["live_window"].describe().round(1).to_string())
    print("\nTrust score stats:")
    print(det["trust_score"].describe().round(3).to_string())
    if det["attacker"].sum() > 0:
        print("\nTrust by attacker label:")
        print(det.groupby("attacker")["trust_score"].describe().round(3).to_string())
    return df


# ═══════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════

STATE_COLORS = {"Normal":"#2ecc71","Transitional":"#f39c12","Critical":"#e74c3c"}

def plot_results(df, save_path="intas_results.png", max_points=4000):
    det = df[df["phase"] == 1].dropna(subset=["trust_score","adaptive_threshold"])
    if len(det) > max_points:
        det = det.sample(max_points, random_state=42).sort_values("timestamp")

    t = det["timestamp"]
    fig = plt.figure(figsize=(15, 13), facecolor="#0f1117")
    gs  = gridspec.GridSpec(4, 1, figure=fig, hspace=0.48)
    axes = [fig.add_subplot(gs[i]) for i in range(4)]

    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#aaa", labelsize=9)
        for sp in ax.spines.values(): sp.set_edgecolor("#30363d")
        ax.xaxis.label.set_color("#aaa")
        ax.yaxis.label.set_color("#aaa")
        ax.title.set_color("#e6edf3")

    # Plot 1 — Trust vs Threshold coloured by state
    ax1 = axes[0]
    for state, col in STATE_COLORS.items():
        mask = det["state"] == state
        ax1.scatter(t[mask], det.loc[mask,"trust_score"],
                    s=5, alpha=0.5, color=col, label=state, zorder=3)
    ax1.plot(t, det["adaptive_threshold"], color="#f0883e", lw=1.4,
             ls="--", label="Frozen threshold", zorder=4)
    if det["attacker"].sum() > 0:
        atk = det["attacker"] == 1
        ax1.scatter(t[atk], det.loc[atk,"trust_score"],
                    s=10, marker="x", color="white", alpha=0.7,
                    label="Attacker (GT)", zorder=5)
    ax1.set_title("Plot 1 — Trust Score vs Frozen Baseline Threshold (coloured by state)",
                  fontsize=11, pad=8)
    ax1.set_ylabel("Trust"); ax1.set_ylim(-0.05, 1.05)
    ax1.legend(fontsize=8, facecolor="#1c2128", edgecolor="#30363d",
               labelcolor="#ccc", ncol=2)

    # Plot 2 — corr_pos_speed
    ax2 = axes[1]
    ax2.scatter(t, det["corr_pos_speed"], s=3, alpha=0.4, color="#3fb950")
    ax2.axhline(0, color="#555", lw=0.8, ls=":")
    ax2.set_title("Plot 2 — Position Distance ↔ Speed Correlation (movement consistency)",
                  fontsize=11, pad=8)
    ax2.set_ylabel("Pearson r"); ax2.set_ylim(-1.1, 1.1)

    # Plot 3 — corr_speed_accel
    ax3 = axes[2]
    ax3.scatter(t, det["corr_speed_accel"], s=3, alpha=0.4, color="#d2a8ff")
    ax3.axhline(0, color="#555", lw=0.8, ls=":")
    ax3.set_title("Plot 3 — Speed ↔ Acceleration Correlation (motion smoothness)",
                  fontsize=11, pad=8)
    ax3.set_ylabel("Pearson r"); ax3.set_ylim(-1.1, 1.1)

    # Plot 4 — Live entropy + window size
    ax4 = axes[3]
    ax4b = ax4.twinx()
    ax4.scatter(t, det["live_entropy"],  s=3, alpha=0.4, color="#ffa657", label="Entropy")
    ax4b.scatter(t, det["live_window"], s=3, alpha=0.3, color="#79c0ff", label="Window")
    ax4.set_ylabel("Entropy", color="#ffa657")
    ax4b.set_ylabel("Window size", color="#79c0ff")
    ax4.set_ylim(-0.05, 1.15); ax4b.set_ylim(W_MIN - 2, W_MAX + 5)
    ax4.set_title("Plot 4 — Live Entropy & Dynamic Window  (high entropy → smaller window)",
                  fontsize=11, pad=8)
    ax4.set_xlabel("Simulation time (s)")
    ax4.tick_params(axis="y", colors="#ffa657")
    ax4b.tick_params(axis="y", colors="#79c0ff")

    for ax in axes[:3]: ax.set_xticklabels([])

    plt.suptitle(
        "InTAS — Dual-Phase Adaptive Trust Pipeline\n"
        "Phase 1: per-receiver baseline learning  |  "
        "Phase 2: frozen threshold + entropy-driven window",
        fontsize=12, color="#e6edf3", y=0.995
    )
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    print(f"✓ Plot saved → {save_path}")
    plt.show()


# ═══════════════════════════════════════════════════════════════
# EXPORT
# ═══════════════════════════════════════════════════════════════

def export_research_table(df, save_path="intas_research_table.csv"):
    det = df[df["phase"] == 1][[
        "timestamp","receiver","corr_pos_speed","corr_speed_accel",
        "trust_score","adaptive_threshold","live_entropy","live_window",
        "state","attacker"
    ]].copy().round(4)
    det.columns = ["time","receiver","corr_pos_speed","corr_speed_accel",
                   "trust","threshold","live_entropy","live_window","state","attacker"]
    det.to_csv(save_path, index=False)
    print(f"\n✓ Research table → {save_path}  ({len(det):,} rows)")
    print("\nState distribution:")
    print(det["state"].value_counts().to_string())
    print("\nSample:")
    print(det.head(10).to_string(index=False))
    return det


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":

    DATA_FOLDER = r"F:\Ph.D\jexp\data\InTAS_highway_2Train\InTAS_urban_2_suddenStop\Train\InTAS_urban_2_suddenStop\urban_2_suddenStop"
    GT_PATH     = r"F:\Ph.D\jexp\data\InTAS_urban_2_Train_groundTruth.json"
    OUT_PREFIX  = r"F:\Ph.D\jexp\output\InTas\intas_suddenStop_dualphase"

    print("Loading InTAS dataset...")
    df_raw = load_intas_json(folder=DATA_FOLDER)

    if GT_PATH and os.path.exists(GT_PATH):
        df_raw = apply_ground_truth(df_raw, GT_PATH)
    else:
        print("  ⚠ Ground truth not applied")

    df = run_pipeline(df_raw)

    plot_results(df,            save_path=OUT_PREFIX + "_results.png")
    export_research_table(df,   save_path=OUT_PREFIX + "_research_table.csv")
