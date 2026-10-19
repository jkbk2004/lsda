#!/usr/bin/env python3

from pathlib import Path
import sys

HRRRCAST_SRC = (
    Path(__file__).resolve().parents[2]
    / "src"
)

if str(HRRRCAST_SRC) not in sys.path:
    sys.path.insert(
        0,
        str(HRRRCAST_SRC),
    )

import tensorflow as tf

from fcst import make_noise


rho = 0.9

anchor = tf.random.stateless_normal(
    [1, 267, 247, 138],
    seed=[0, 0],
)

for hour in [1, 2, 3]:

    noise = make_noise(
        anchor,
        hour,
        0,
        rho,
    )

    print()
    print("=" * 80)
    print(f"HOUR {hour}")
    print("=" * 80)

    print(
        "mean",
        float(tf.reduce_mean(noise))
    )

    print(
        "std",
        float(tf.math.reduce_std(noise))
    )

    print(
        "min",
        float(tf.reduce_min(noise))
    )

    print(
        "max",
        float(tf.reduce_max(noise))
    )

    print(
        noise[0, 0, 0, :10].numpy()
    )
