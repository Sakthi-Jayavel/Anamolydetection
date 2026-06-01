import os
import json
import pandas as pd
import numpy as np

# ============================================================
# DATASET PATH
# ============================================================

DATASET_FOLDER = r"F:\Ph.D\jexp\data\InTAS_highway_2Train\InTAS_highway_2_constantPositionOffsetu\highway_2_constantPositionOffset_train"

OUTPUT_CSV = "research_table.csv"

# ============================================================
# STORAGE
# ============================================================

rows = []

# ============================================================
# FILES
# ============================================================

files = [
    f for f in os.listdir(DATASET_FOLDER)
    if f.endswith(".json")
]

print("\nTotal JSON files:", len(files))

# ============================================================
# HELPER
# ============================================================

def parse_position(pos_string):

    try:

        x, y, z = pos_string.split(",")

        return float(x), float(y), float(z)

    except:

        return np.nan, np.nan, np.nan

# ============================================================
# PROCESS FILES
# ============================================================

for idx, file in enumerate(files):

    path = os.path.join(DATASET_FOLDER, file)

    print(f"[{idx+1}/{len(files)}] {file}")

    try:

        with open(path, "r") as f:

            data = json.load(f)

        for msg in data:

            row = {}

            # =================================================
            # BASIC
            # =================================================

            row["receiver_id"] = file

            row["messageID"] = msg.get("messageID", np.nan)

            row["rcvTime"] = msg.get("rcvTime", np.nan)
            row["sendTime"] = msg.get("sendTime", np.nan)

            row["sender_alias"] = msg.get("sender_alias", np.nan)
            row["sender_id"] = msg.get("sender_id", np.nan)

            row["attacker"] = msg.get("attacker", 0)

            # =================================================
            # SENDER
            # =================================================

            sender = msg.get("sender", {})

            sx, sy, sz = parse_position(
                sender.get("pos", "")
            )

            row["snd_x"] = sx
            row["snd_y"] = sy
            row["snd_z"] = sz

            row["snd_speed"] = sender.get("spd", np.nan)
            row["snd_accel"] = sender.get("acl", np.nan)
            row["snd_heading"] = sender.get("hed", np.nan)

            row["snd_speed_noise"] = sender.get("spd_noise", np.nan)
            row["snd_accel_noise"] = sender.get("acl_noise", np.nan)
            row["snd_heading_noise"] = sender.get("hed_noise", np.nan)

            row["snd_edge_dist"] = sender.get(
                "distance_to_road_edge",
                np.nan
            )

            # =================================================
            # RECEIVER
            # =================================================

            receiver = msg.get("receiver", {})

            rx, ry, rz = parse_position(
                receiver.get("pos", "")
            )

            row["rcv_x"] = rx
            row["rcv_y"] = ry
            row["rcv_z"] = rz

            row["rcv_speed"] = receiver.get("spd", np.nan)
            row["rcv_accel"] = receiver.get("acl", np.nan)
            row["rcv_heading"] = receiver.get("hed", np.nan)

            row["rcv_speed_noise"] = receiver.get("spd_noise", np.nan)
            row["rcv_accel_noise"] = receiver.get("acl_noise", np.nan)
            row["rcv_heading_noise"] = receiver.get("hed_noise", np.nan)

            # =================================================
            # DERIVED FEATURES
            # =================================================

            if not pd.isna(sx) and not pd.isna(rx):

                dx = sx - rx
                dy = sy - ry

                row["relative_distance"] = np.sqrt(
                    dx**2 + dy**2
                )

            else:

                row["relative_distance"] = np.nan

            # message delay

            if not pd.isna(row["rcvTime"]) and not pd.isna(row["sendTime"]):

                row["message_delay"] = (
                    row["rcvTime"] - row["sendTime"]
                )

            else:

                row["message_delay"] = np.nan

            # speed difference

            if not pd.isna(row["snd_speed"]) and not pd.isna(row["rcv_speed"]):

                row["speed_difference"] = abs(
                    row["snd_speed"] - row["rcv_speed"]
                )

            else:

                row["speed_difference"] = np.nan

            # accel difference

            if not pd.isna(row["snd_accel"]) and not pd.isna(row["rcv_accel"]):

                row["accel_difference"] = abs(
                    row["snd_accel"] - row["rcv_accel"]
                )

            else:

                row["accel_difference"] = np.nan

            # heading difference

            if not pd.isna(row["snd_heading"]) and not pd.isna(row["rcv_heading"]):

                row["heading_difference"] = abs(
                    row["snd_heading"] - row["rcv_heading"]
                )

            else:

                row["heading_difference"] = np.nan

            rows.append(row)

    except Exception as e:

        print("ERROR:", e)

# ============================================================
# DATAFRAME
# ============================================================

df = pd.DataFrame(rows)

print("\n================================================")
print("DATAFRAME CREATED")
print("================================================")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nColumns:")
print(df.columns.tolist())

# ============================================================
# CLEAN
# ============================================================

df = df.replace([np.inf, -np.inf], np.nan)

# IMPORTANT
# DO NOT DROP EVERYTHING

df = df.fillna(0)

print("\nAfter cleanup:", len(df))

# ============================================================
# SAVE
# ============================================================

df.to_csv(OUTPUT_CSV, index=False)

print("\n================================================")
print("RESEARCH TABLE SAVED")
print("================================================")

print(OUTPUT_CSV)