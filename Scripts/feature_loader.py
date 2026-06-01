"""
feature_extraction.py
=========================================================
STEP 0 — FEATURE EXTRACTION PIPELINE

Purpose:
    Convert nested V2X JSON logs into a clean
    multivariate behavioural research table.

This version is UPDATED for:

✓ Same-device multivariate signal modelling
✓ Sender internal behaviour
✓ Receiver internal behaviour
✓ Interaction consistency features
✓ Graph-based anomaly detection

OUTPUT:
    research_table.csv

=========================================================
"""

import os
import json
import glob
import numpy as np
import pandas as pd
from tqdm import tqdm


# ═══════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════

JSON_FOLDER = r"F:\Ph.D\jexp\data\InTAS_highway_2Train\InTAS_highway_2_constantPositionOffset\Train\InTAS_highway_2_constantPositionOffset"

OUTPUT_CSV = r"F:\Ph.D\jexp\output\highway_2_constantPositionOffset_research_table.csv"


# ═══════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════

def parse_position(pos_string):
    """
    Convert:
        "215251.9,449737.2,0.0"

    into:
        x, y, z
    """

    try:

        parts = str(pos_string).split(",")

        x = float(parts[0])
        y = float(parts[1])
        z = float(parts[2])

        return x, y, z

    except:

        return np.nan, np.nan, np.nan


def euclidean_distance(x1, y1, x2, y2):

    return np.sqrt(
        (x2 - x1) ** 2 +
        (y2 - y1) ** 2
    )


def heading_difference(h1, h2):

    diff = abs(h1 - h2)

    if diff > 180:
        diff = 360 - diff

    return diff


# ═══════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ═══════════════════════════════════════════════════════

def extract_features(record):

    try:

        sender   = record["sender"]
        receiver = record["receiver"]

        # =================================================
        # POSITIONS
        # =================================================

        snd_x, snd_y, snd_z = parse_position(
            sender.get("pos", "0,0,0")
        )

        rcv_x, rcv_y, rcv_z = parse_position(
            receiver.get("pos", "0,0,0")
        )

        # =================================================
        # SENDER INTERNAL SIGNALS
        # =================================================

        snd_speed = float(
            sender.get("spd", 0)
        )

        snd_accel = float(
            sender.get("acl", 0)
        )

        snd_heading = float(
            sender.get("hed", 0)
        )

        snd_speed_noise = float(
            sender.get("spd_noise", 0)
        )

        snd_accel_noise = float(
            sender.get("acl_noise", 0)
        )

        snd_heading_noise = float(
            sender.get("hed_noise", 0)
        )

        snd_edge_dist = float(
            sender.get("distance_to_road_edge", 0)
        )

        # =================================================
        # RECEIVER INTERNAL SIGNALS
        # =================================================

        rcv_speed = float(
            receiver.get("spd", 0)
        )

        rcv_accel = float(
            receiver.get("acl", 0)
        )

        rcv_heading = float(
            receiver.get("hed", 0)
        )

        rcv_speed_noise = float(
            receiver.get("spd_noise", 0)
        )

        rcv_accel_noise = float(
            receiver.get("acl_noise", 0)
        )

        rcv_heading_noise = float(
            receiver.get("hed_noise", 0)
        )

        # =================================================
        # INTERACTION FEATURES
        # =================================================

        relative_distance = euclidean_distance(
            snd_x, snd_y,
            rcv_x, rcv_y
        )

        message_delay = (
            float(record["rcvTime"])
            -
            float(record["sendTime"])
        )

        # OPTIONAL RELATIONSHIP FEATURES
        # (secondary features now)

        speed_difference = abs(
            snd_speed - rcv_speed
        )

        accel_difference = abs(
            snd_accel - rcv_accel
        )

        heading_diff = heading_difference(
            snd_heading,
            rcv_heading
        )

        # =================================================
        # LABEL
        # =================================================

        attacker = int(
            record.get("attacker", 0)
        )

        # =================================================
        # FINAL MULTIVARIATE FEATURE VECTOR
        # =================================================

        row = {

            # ─────────────────────────────────────────
            # METADATA
            # ─────────────────────────────────────────

            "rcvTime":
                record.get("rcvTime", 0),

            "sendTime":
                record.get("sendTime", 0),

            "sender_id":
                record.get("sender_id", ""),

            "messageID":
                record.get("messageID", 0),

            # ─────────────────────────────────────────
            # SENDER POSITION
            # ─────────────────────────────────────────

            "snd_x": snd_x,
            "snd_y": snd_y,
            "snd_z": snd_z,

            # ─────────────────────────────────────────
            # RECEIVER POSITION
            # ─────────────────────────────────────────

            "rcv_x": rcv_x,
            "rcv_y": rcv_y,
            "rcv_z": rcv_z,

            # ─────────────────────────────────────────
            # SENDER INTERNAL SIGNALS
            # ─────────────────────────────────────────

            "snd_speed":
                snd_speed,

            "snd_accel":
                snd_accel,

            "snd_heading":
                snd_heading,

            "snd_speed_noise":
                snd_speed_noise,

            "snd_accel_noise":
                snd_accel_noise,

            "snd_heading_noise":
                snd_heading_noise,

            "snd_edge_dist":
                snd_edge_dist,

            # ─────────────────────────────────────────
            # RECEIVER INTERNAL SIGNALS
            # ─────────────────────────────────────────

            "rcv_speed":
                rcv_speed,

            "rcv_accel":
                rcv_accel,

            "rcv_heading":
                rcv_heading,

            "rcv_speed_noise":
                rcv_speed_noise,

            "rcv_accel_noise":
                rcv_accel_noise,

            "rcv_heading_noise":
                rcv_heading_noise,

            # ─────────────────────────────────────────
            # INTERACTION FEATURES
            # ─────────────────────────────────────────

            "relative_distance":
                relative_distance,

            "message_delay":
                message_delay,

            # OPTIONAL RELATIONSHIP FEATURES

            "speed_difference":
                speed_difference,

            "accel_difference":
                accel_difference,

            "heading_difference":
                heading_diff,

            # ─────────────────────────────────────────
            # LABEL
            # ─────────────────────────────────────────

            "attacker":
                attacker
        }

        return row

    except Exception as e:

        print(f"Feature extraction error: {e}")

        return None


# ═══════════════════════════════════════════════════════
# LOAD JSON FILES
# ═══════════════════════════════════════════════════════

def load_json_folder(folder):

    rows = []

    json_files = glob.glob(
        os.path.join(folder, "*.json")
    )

    print(f"\nFound {len(json_files)} JSON files")

    for file in tqdm(json_files):

        try:

            with open(file, "r", encoding="utf-8") as f:

                data = json.load(f)

            # file contains list of records

            if isinstance(data, list):

                for record in data:

                    row = extract_features(record)

                    if row is not None:
                        rows.append(row)

            # file contains single record

            elif isinstance(data, dict):

                row = extract_features(data)

                if row is not None:
                    rows.append(row)

        except Exception as e:

            print(f"\nError reading file:")
            print(file)
            print(e)

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════

if __name__ == "__main__":

    print("\n━━━ STEP 0 — FEATURE EXTRACTION ━━━")

    # =====================================================
    # LOAD JSON DATA
    # =====================================================

    print("\nLoading JSON files...")

    df = load_json_folder(JSON_FOLDER)

    # =====================================================
    # VALIDATION
    # =====================================================

    print("\n✓ Extraction complete")

    print(f"\nRows extracted: {len(df):,}")

    print("\nColumns:")
    print(df.columns.tolist())

    # remove invalid rows

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna()

    print(f"\nRows after cleanup: {len(df):,}")

    # sort by receive time

    df = df.sort_values(
        "rcvTime"
    )

    df = df.reset_index(drop=True)

    # =====================================================
    # SAVE CSV
    # =====================================================

    os.makedirs(
        os.path.dirname(OUTPUT_CSV),
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    print("\n✓ Research table saved:")
    print(OUTPUT_CSV)

    # =====================================================
    # DATASET SUMMARY
    # =====================================================

    print("\n━━━ DATASET SUMMARY ━━━")

    print(f"\nAttack samples : {df['attacker'].sum():,}")

    print(f"Normal samples : {(df['attacker']==0).sum():,}")

    # =====================================================
    # FEATURE STATISTICS
    # =====================================================

    summary_cols = [

        "snd_speed",
        "snd_accel",
        "snd_heading",

        "rcv_speed",
        "rcv_accel",
        "rcv_heading",

        "relative_distance",
        "message_delay",

        "speed_difference",
        "heading_difference"
    ]

    print("\nFeature statistics:\n")

    print(
        df[summary_cols]
        .describe()
        .round(3)
        .to_string()
    )

    print("\n✓ Ready for Step 1 — Graph Construction")