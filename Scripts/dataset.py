import json
import pandas as pd

# -----------------------------------
# LOAD JSON FILE
# -----------------------------------

file_path = r"F:\Ph.D\jexp\data\InTAS_highway_2Train\InTAS_highway_2_trainE\veh_1412.json"

with open(file_path, 'r') as f:
    data = json.load(f)

# -----------------------------------
# EXTRACT FEATURES
# -----------------------------------

rows = []

for item in data:

    try:

        receiver = item["receiver"]

        # Split position
        pos = receiver["pos"].split(",")

        row = {

            # Timestamp
            "timestamp": float(item["rcvTime"]),

            # Position
            "pos_x": float(pos[0]),
            "pos_y": float(pos[1]),

            # Speed
            "speed": float(receiver["spd"]),

            # Acceleration
            "acceleration": float(receiver["acl"]),

            # Heading
            "heading": float(receiver["hed"])
        }

        rows.append(row)

    except Exception as e:
        print("Error:", e)

# -----------------------------------
# CREATE DATAFRAME
# -----------------------------------

df = pd.DataFrame(rows)

# -----------------------------------
# SHOW DATA
# -----------------------------------

print(df.head())

# -----------------------------------
# SAVE CSV
# -----------------------------------

df.to_csv("F:\\Ph.D\\jexp\\data\\InTAS_highway_2Train\\normalextracted_features.csv", index=False)

print("\nSaved: F:\\Ph.D\\jexp\\data\\InTAS_highway_2Train\\normalextracted_features.csv")