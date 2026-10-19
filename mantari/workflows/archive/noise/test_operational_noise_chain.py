#!/usr/bin/env python3

from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

HRRRCAST_SRC = (
    Path(__file__).resolve().parents[2] / "src"
)

sys.path.insert(
    0,
    str(HRRRCAST_SRC),
)

from fcst import make_noise

rho = 0.9

anchor = tf.random.stateless_normal(
    [1, 267, 247, 138],
    seed=[0, 0],
)

print()
print("=" * 80)
print("MANTARI STYLE")
print("=" * 80)

for hour in [1, 2, 3]:

    n = make_noise(
        anchor,
        hour,
        0,
        rho,
    )

    print(
        f"H{hour}",
        float(tf.reduce_mean(n)),
    )

print()
print("=" * 80)
print("OPERATIONAL STYLE")
print("=" * 80)

cur = anchor

for hour in [1, 2, 3]:

    cur = make_noise(
        cur,
        hour,
        0,
        rho,
    )

    print(
        f"H{hour}",
        float(tf.reduce_mean(cur)),
    )
