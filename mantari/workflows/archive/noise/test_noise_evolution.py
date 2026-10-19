#!/usr/bin/env python3

from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

# --------------------------------------------------
# HRRRCast imports
# --------------------------------------------------

HRRRCAST_SRC = (
    Path(__file__).resolve().parents[2]
    / "src"
)

sys.path.insert(
    0,
    str(HRRRCAST_SRC),
)

from fcst import make_noise

# --------------------------------------------------
# Helper
# --------------------------------------------------

def summarize(name, x):

    x = x.numpy()

    print(
        f"{name:16s}"
        f" mean={np.mean(x):12.6f}"
        f" std={np.std(x):12.6f}"
        f" min={np.min(x):12.6f}"
        f" max={np.max(x):12.6f}"
    )


# --------------------------------------------------
# Setup
# --------------------------------------------------

NY = 267
NX = 247

PREDICTED_CHANNELS = 138

RHO = 0.9

print()
print("=" * 80)
print("NOISE EVOLUTION TEST")
print("=" * 80)

# --------------------------------------------------
# Anchor
# --------------------------------------------------

anchor_noise = tf.random.stateless_normal(
    shape=(
        1,
        NY,
        NX,
        PREDICTED_CHANNELS,
    ),
    seed=[0, 0],
    dtype=tf.float32,
)

summarize(
    "anchor",
    anchor_noise,
)

# --------------------------------------------------
# Hour 1
# --------------------------------------------------

noise_1 = make_noise(
    anchor_noise,
    1,
    0,
    RHO,
)

summarize(
    "hour1",
    noise_1,
)

# --------------------------------------------------
# Hour 2
# --------------------------------------------------

noise_2 = make_noise(
    anchor_noise,
    2,
    0,
    RHO,
)

summarize(
    "hour2",
    noise_2,
)

# --------------------------------------------------
# Hour 3
# --------------------------------------------------

noise_3 = make_noise(
    anchor_noise,
    3,
    0,
    RHO,
)

summarize(
    "hour3",
    noise_3,
)

# --------------------------------------------------
# Differences
# --------------------------------------------------

print()
print("=" * 80)
print("DIFFERENCES")
print("=" * 80)

for name, a, b in [
    ("1->2", noise_1, noise_2),
    ("2->3", noise_2, noise_3),
    ("1->3", noise_1, noise_3),
]:

    diff = a - b

    print(
        f"{name:8s}"
        f" rmse={float(tf.sqrt(tf.reduce_mean(diff**2))):12.6f}"
        f" mae={float(tf.reduce_mean(tf.abs(diff))):12.6f}"
    )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
