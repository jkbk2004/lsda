#!/usr/bin/env python3

import numpy as np

from mantari.normalization import (
    ForecastNormalizer,
)

NPZ = (
    "/home/jonggyunkim/runs/s3/HRRRCast-live/"
    "subrun.ref/20260811/00/"
    "hrrr_20260811_00.npz"
)

hrrr = np.load(
    NPZ,
    allow_pickle=True,
)

pl_vars = list(
    hrrr["pl_vars"]
)

sfc_vars = list(
    hrrr["sfc_vars"]
)

levels = list(
    hrrr["levels"]
)

print()
print("=" * 80)
print("CHANNEL MAPPING")
print("=" * 80)

n_pl = (
    len(pl_vars)
    * len(levels)
)

print(
    "number pressure-level channels:",
    n_pl
)

print()

for i, var in enumerate(sfc_vars):

    channel = n_pl + i

    print(
        f"{channel:4d}",
        str(var),
    )

print()

normalizer = ForecastNormalizer()

means, stds = (
    normalizer.build_channel_stats(
        pl_vars,
        sfc_vars,
        levels,
    )
)

print()
print("=" * 80)
print("SURFACE VARIABLE NORMALIZATION")
print("=" * 80)

for i, var in enumerate(sfc_vars):

    channel = n_pl + i

    print(
        f"{channel:4d}",
        f"{str(var):15s}",
        f"mean={means[channel]:12.55f}",
        f"std={stds[channel]:12.5f}",
    )

print()

if "T2M" in sfc_vars:

    idx = sfc_vars.index(
        "T2M"
    )

    t2m_channel = (
        n_pl + idx
    )

    print()
    print("=" * 80)
    print("T2M CHANNEL")
    print("=" * 80)

    print(
        "T2M channel =",
        t2m_channel,
    )

    print(
        "T2M mean    =",
        means[t2m_channel],
    )

    print(
        "T2M std     =",
        stds[t2m_channel],
    )

    print()

    #
    # Convert diagnostic values
    #

    samples = np.array(
        [
            -0.5,
            0.0,
            1.0,
            2.0,
            3.0,
        ]
    )

    physical = (
        samples
        * stds[t2m_channel]
        + means[t2m_channel]
    )

    print(
        "Normalized samples:"
    )
    print(
        samples
    )

    print()

    print(
        "Converted Kelvin:"
    )
    print(
        physical
    )

else:

    print(
        "T2M not found in sfc_vars"
    )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
