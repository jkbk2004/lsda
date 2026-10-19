#!/usr/bin/env python3

from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

# --------------------------------------------------
# HRRRCast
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
# Constants
# --------------------------------------------------

NY = 267
NX = 247
NCHAN = 138

# --------------------------------------------------
# Anchor noise
# --------------------------------------------------

anchor = tf.random.stateless_normal(
    shape=(1, NY, NX, NCHAN),
    seed=[0, 0],
    dtype=tf.float32,
)

# --------------------------------------------------
# Generate noise
# --------------------------------------------------

noise = {}

for hour in [1, 2, 3]:

    noise[hour] = make_noise(
        anchor,
        hour,
        0,
        0.9,
    ).numpy()

# --------------------------------------------------
# Basic statistics
# --------------------------------------------------

for hour in [1, 2, 3]:

    x = noise[hour]

    print()
    print("#" * 80)
    print(f"HOUR {hour}")
    print("#" * 80)

    print(
        "mean =",
        float(np.mean(x))
    )

    print(
        "std =",
        float(np.std(x))
    )

    print(
        "min =",
        float(np.min(x))
    )

    print(
        "max =",
        float(np.max(x))
    )

    print()
    print(
        "sample =",
        x[0, 0, 0, :20]
    )

# --------------------------------------------------
# Evolution diagnostics
# --------------------------------------------------

pairs = [
    (1, 2),
    (2, 3),
    (1, 3),
]

for h1, h2 in pairs:

    diff = noise[h2] - noise[h1]

    print()
    print("=" * 80)
    print(f"H{h1} -> H{h2}")
    print("=" * 80)

    print(
        "RMSE =",
        np.sqrt(
            np.mean(diff ** 2)
        )
    )

    print(
        "MAE =",
        np.mean(
            np.abs(diff)
        )
    )

    print(
        "MAXABS =",
        np.max(
          np.abs(diff)
        )
    )

# --------------------------------------------------
# Channel diagnostics
# --------------------------------------------------

print()
print("=" * 80)
print("TOP CHANNELS H1 -> H2")
print("=" * 80)

diff12 = noise[2] - noise[1]

errs = []

for c in range(NCHAN):

    err = np.max(
        np.abs(
            diff12[..., c]
        )
    )

    errs.append(
        (err, c)
    )

errs.sort(
    reverse=True,
    key=lambda x: x[0]
)

for err, c in errs[:20]:

    print(
        f"{c:3d} {err:.8f}"
    )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
