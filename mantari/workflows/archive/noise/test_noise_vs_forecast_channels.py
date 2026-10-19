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


# --------------------------------------------------
# Anchor
# --------------------------------------------------

anchor = tf.random.stateless_normal(
    [1, 267, 247, 138],
    seed=[0, 0],
)

# --------------------------------------------------
# Noise fields
# --------------------------------------------------

n1 = make_noise(
    anchor,
    1,
    0,
    0.9,
).numpy()

n2 = make_noise(
    anchor,
    2,
    0,
    0.9,
).numpy()

n3 = make_noise(
    anchor,
    3,
    0,
    0.9,
).numpy()

# --------------------------------------------------
# Forecast fields
# --------------------------------------------------

f1 = np.load(
    "operational_forecast_f01.npy"
)

f2 = np.load(
    "operational_forecast_f02.npy"
)

f3 = np.load(
    "operational_forecast_f03.npy"
)

# --------------------------------------------------
# Differences
# --------------------------------------------------

dn12 = n2 - n1
dn23 = n3 - n2

df12 = f2 - f1
df23 = f3 - f2

# --------------------------------------------------
# Dominant forecast channels
# --------------------------------------------------

channels = [

    40,
    41,
    42,
    43,
    44,
    45,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    58,
    59,

    122,

    129,
    130,
    131,
    132,
    133,
    134,
    135,
    136,
    137,

]

print()
print("=" * 80)
print("NOISE VS FORECAST EVOLUTION")
print("=" * 80)

for c in channels:

    try:

        noise_channel = min(
            c,
            dn12.shape[-1] - 1,
        )

        a12 = dn12[..., noise_channel].ravel()
        b12 = df12[..., c].ravel()

        a23 = dn23[..., noise_channel].ravel()
        b23 = df23[..., c].ravel()

        corr12 = np.corrcoef(
            a12,
            b12,
        )[0, 1]

        corr23 = np.corrcoef(
            a23,
            b23,
        )[0, 1]

        print(
            f"{c:3d} "
            f"corr12={corr12: .4f} "
            f"corr23={corr23: .4f}"
        )

    except Exception as e:

        print(
            f"{c:3d} ERROR {e}"
        )

# --------------------------------------------------
# Global evolution
# --------------------------------------------------

print()
print("=" * 80)
print("GLOBAL")
print("=" * 80)

print(
    "forecast 1->2 RMSE =",
    np.sqrt(
        np.mean(df12 ** 2)
    )
)

print(
    "forecast 2->3 RMSE =",
    np.sqrt(
        np.mean(df23 ** 2)
    )
)

print(
    "noise 1->2 RMSE =",
    np.sqrt(
        np.mean(dn12 ** 2)
    )
)

print(
    "noise 2->3 RMSE =",
    np.sqrt(
        np.mean(dn23 ** 2)
    )
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
