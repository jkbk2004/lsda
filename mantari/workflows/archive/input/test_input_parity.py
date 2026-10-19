#!/usr/bin/env python3

from pathlib import Path

import yaml
import numpy as np

from mantari.common import TEST_CONFIG
from mantari.ls3dvar.input_builder import (
    build_operational_input,
)

# =====================================================
# HELPERS
# =====================================================

def stats(name, x):

    print(
        f"{name:30s} "
        f"mean={np.mean(x):10.6f} "
        f"std={np.std(x):10.6f} "
        f"min={np.min(x):10.6f} "
        f"max={np.max(x):10.6f}"
    )


def compare(name, a, b):

    diff = a - b

    rmse = np.sqrt(
        np.mean(
            diff ** 2
        )
    )

    mae = np.mean(
        np.abs(diff)
    )

    print(
        f"{name:30s} "
        f"rmse={rmse:12.6f} "
        f"mae={mae:12.6f}"
    )


# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# =====================================================
# LOAD NPZ
# =====================================================

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

# =====================================================
# BUILD INPUT
# =====================================================

print()
print("=" * 80)
print("BUILD INPUT")
print("=" * 80)

X = build_operational_input(
    hrrr,
    gfs,
)

print(
    "shape:",
    X.shape,
)

# =====================================================
# CHANNEL COUNTS
# =====================================================

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

gfs_channels = (
    gfs["model_input"].shape[-1]
)

static_channels = (
    hrrr["model_input"].shape[-1]
    - predicted_channels
)

print()
print(
    "predicted_channels:",
    predicted_channels,
)

print(
    "gfs_channels:",
    gfs_channels,
)

print(
    "static_channels:",
    static_channels,
)

# =====================================================
# SPLIT INPUT
# =====================================================

idx = 0

pred = X[
    ...,
    idx : idx + predicted_channels
]

idx += predicted_channels

forcing = X[
    ...,
    idx : idx + gfs_channels
]

idx += gfs_channels

diffusion = X[
    ...,
    idx : idx + predicted_channels
]

idx += predicted_channels

static = X[
    ...,
    idx : idx + static_channels
]

idx += static_channels

date = X[
    ...,
    idx : idx + 7
]

idx += 7

step = X[
    ...,
    idx : idx + 1
]

idx += 1

lead = X[
    ...,
    idx : idx + 1
]

# =====================================================
# SUMMARY
# =====================================================

print()
print("=" * 80)
print("INPUT SECTIONS")
print("=" * 80)

stats(
    "predicted_state",
    pred,
)

stats(
    "forcing",
    forcing,
)

stats(
    "diffusion",
    diffusion,
)

stats(
    "static",
    static,
)

stats(
    "date",
    date,
)

stats(
    "step",
    step,
)

stats(
    "lead",
    lead,
)

# =====================================================
# CRITICAL CHANNELS
# =====================================================

print()
print("=" * 80)
print("TAIL CHANNELS")
print("=" * 80)

print(
    X[0,0,0,-20:]
)

print()

print(
    "step value:",
    float(
        step[0,0,0,0]
    )
)

print(
    "lead value:",
    float(
        lead[0,0,0,0]
    )
)

# =====================================================
# OPERATIONAL EXPECTATION
# =====================================================

print()
print("=" * 80)
print("CHECK AGAINST FCST.PY")
print("=" * 80)

print(
    """
Compare these numbers to:

OP X_BASE F01

printed from fcst.py

Especially:

date channels
step value
lead value

and the last 20 channels.
"""
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
