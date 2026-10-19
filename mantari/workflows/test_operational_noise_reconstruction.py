#!/usr/bin/env python3

from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

from mantari.common import TEST_CONFIG
from mantari.ls3dvar.input_builder import (
    build_operational_input,
)

# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

# =====================================================
# INPUT DIMENSIONS
# =====================================================

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

ny = hrrr["model_input"].shape[1]
nx = hrrr["model_input"].shape[2]

print()
print("=" * 80)
print("GRID")
print("=" * 80)

print(
    "ny:",
    ny,
)

print(
    "nx:",
    nx,
)

print(
    "predicted_channels:",
    predicted_channels,
)

# =====================================================
# OPERATIONAL ANCHOR
# =====================================================

member = 0

operational_noise = tf.random.stateless_normal(
    shape=(
        1,
        ny,
        nx,
        predicted_channels,
    ),
    seed=[0, member],
    dtype=tf.float32,
).numpy()

# =====================================================
# CURRENT LS3DVAR BLOCK
# =====================================================

ls3dvar_noise = np.ones(
    (
        1,
        ny,
        nx,
        predicted_channels,
    ),
    dtype=np.float32,
)

# =====================================================
# STATS
# =====================================================

print()
print("=" * 80)
print("NOISE STATS")
print("=" * 80)

print()

print(
    "operational mean/std:",
    np.mean(
        operational_noise
    ),
    np.std(
        operational_noise
    ),
)

print()

print(
    "ls3dvar mean/std:",
    np.mean(
        ls3dvar_noise
    ),
    np.std(
        ls3dvar_noise
    ),
)

# =====================================================
# COMPARISON
# =====================================================

diff = (
    ls3dvar_noise
    - operational_noise
)

rmse = np.sqrt(
    np.mean(
        diff ** 2
    )
)

print()
print("=" * 80)
print("PARITY")
print("=" * 80)

print(
    "RMSE:",
    rmse,
)

print(
    "BIAS:",
    np.mean(diff),
)

# =====================================================
# SAVE
# =====================================================

np.save(
    "operational_noise.npy",
    operational_noise,
)

np.save(
    "ls3dvar_noise.npy",
    ls3dvar_noise,
)

print()

print(
    "saved operational_noise.npy"
)

print(
    "saved ls3dvar_noise.npy"
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
