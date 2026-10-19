#!/usr/bin/env python3

import yaml
import numpy as np
import tensorflow as tf

from mantari.common import TEST_CONFIG

from mantari.forecast_state_tf import (
    ForecastStateTF,
)

from mantari.input_builder_tf import (
    InputBuilderTF,
)

# --------------------------------------------------
# CONFIG
# --------------------------------------------------

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# --------------------------------------------------
# LOAD INPUTS
# --------------------------------------------------

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

hrrr_input = hrrr["model_input"]
gfs_input = gfs["model_input"]

# --------------------------------------------------
# CHANNEL COUNTS
# --------------------------------------------------

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

gfs_channels = gfs_input.shape[-1]

static_channels = (
    hrrr_input.shape[-1]
    - predicted_channels
)

print()
print("=" * 80)
print("CHANNEL COUNTS")
print("=" * 80)

print("predicted_channels :", predicted_channels)
print("gfs_channels       :", gfs_channels)
print("static_channels    :", static_channels)

print()
print("HRRR shape :", hrrr_input.shape)
print("GFS  shape :", gfs_input.shape)

# --------------------------------------------------
# FORECAST STATE
# --------------------------------------------------

state = ForecastStateTF(

    state_from_hour=tf.convert_to_tensor(
        hrrr_input[
            ...,
            :predicted_channels
        ],
        dtype=tf.float32,
    ),

    forcing_input=tf.convert_to_tensor(
        gfs_input,
        dtype=tf.float32,
    ),

    init_datetime=str(
        hrrr["init_datetime"]
    ),

    predicted_channels=predicted_channels,

    gfs_channels=gfs_channels,

    static_channels=static_channels,

    static_fields=tf.convert_to_tensor(
        hrrr_input[
            ...,
            predicted_channels:
        ],
        dtype=tf.float32,
    ),
)

# --------------------------------------------------
# INPUT BUILDER
# --------------------------------------------------

builder = InputBuilderTF()

for lead_hour in [1, 2, 3]:

    X = builder.build_input(
        state,
        lead_hour,
    )

    print()
    print("=" * 80)
    print(f"LEAD HOUR {lead_hour}")
    print("=" * 80)

    print("FULL INPUT")
    print("shape:", X.shape)

    start_gfs = predicted_channels
    end_gfs = predicted_channels + gfs_channels

    predicted_slice = X[
        ...,
        :predicted_channels
    ]

    gfs_slice = X[
        ...,
        start_gfs:end_gfs
    ]

    tail_slice = X[
        ...,
        end_gfs:
    ]

    print()
    print("PREDICTED")
    print("shape:", predicted_slice.shape)
    print(
        "mean:",
        float(tf.reduce_mean(predicted_slice))
    )

    print()
    print("GFS")
    print("shape:", gfs_slice.shape)
    print(
        "mean:",
        float(tf.reduce_mean(gfs_slice))
    )

    print()
    print("TAIL")
    print("shape:", tail_slice.shape)
    print(
        "mean:",
        float(tf.reduce_mean(tail_slice))
    )

    print()
    print("LAST 10 CHANNEL MEANS")

    nchan = X.shape[-1]

    for idx in range(
        nchan - 10,
        nchan,
    ):

        mean_val = float(
            tf.reduce_mean(
                X[..., idx]
            )
        )

        print(
            f"{idx:3d}: {mean_val:12.8f}"
        )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
