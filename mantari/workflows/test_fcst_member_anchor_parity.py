#!/usr/bin/env python3

from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

HRRRCAST_SRC = (
    Path(__file__).resolve().parents[2]
    / "src"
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

#
# Operational
#
op = []

cur = anchor

for hour in [1, 2, 3]:


    cur = make_noise(
        cur,
        hour,
        0,
        rho,
    )

    op.append(
        cur.numpy()
    )

#
# Runtime-style
#
rt = []

cur = anchor

for hour in [1, 2, 3]:

    cur = make_noise(
        cur,
        hour,
        0,
        rho,
    )

    rt.append(
        cur.numpy()
    )

#
# Compare
#
for hour in [1, 2, 3]:

    diff = (
        rt[hour - 1]
        - op[hour - 1]
    )

    rmse = np.sqrt(
        np.mean(diff ** 2)
    )

    maxabs = np.max(
        np.abs(diff)
    )

    print()
    print(
        f"H{hour:02d}"
    )

    print(
        "RMSE =",
        rmse
    )

    print(
        "MAXABS =",
        maxabs
    )

    assert rmse < 1e-6
