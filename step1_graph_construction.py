import numpy as np

# =====================================
# LOAD DATA
# =====================================

data = np.load(
    r"F:\Ph.D\jexp\data\SMAP_MSL\data\data\test\P-1.npy"
)

print("Original shape:", data.shape)

# =====================================
# PARAMETERS
# =====================================

WINDOW_SIZE = 100
STRIDE = 10

# =====================================
# CREATE WINDOWS
# =====================================

windows = []

for start in range(
    0,
    len(data) - WINDOW_SIZE + 1,
    STRIDE
):

    window = data[
        start:start + WINDOW_SIZE
    ]

    windows.append(window)

windows = np.array(windows)

print("Window shape:")
print(windows.shape)
np.save("windows.npy", windows)
print("Saved windows.npy successfully")