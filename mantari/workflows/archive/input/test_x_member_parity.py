#!/usr/bin/env python3

import yaml
import numpy as np
import tensorflow as tf

from mantari.common import TEST_CONFIG

from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF


# --------------------------------------------------
# helpers
# --------------------------------------------------

def compute_metrics(a, b):

    diff = a - b

    rmse = np.sqrt(
        np.mean(diff ** 2)
    )

    mae = np.mean(
        np.abs(diff)
    )

    maxabs = np.max(
        np.abs(diff)
    )

    return rmse, mae, maxabs


# --------------------------------------------------
# config
# --------------------------------------------------

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# --------------------------------------------------
# load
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

# --------------------------------------------------
# state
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

builder = InputBuilderTF()

# --------------------------------------------------
# compare
# --------------------------------------------------

for lead in [1, 2, 3]:

    print()
    print("=" * 80)
    print(f"LEAD {lead}")
    print("=" * 80)

    #
    # builder tensor
    #

    x_builder = (
        builder.build_input(
            state,
            lead,
        ).numpy()
    )

    #
    # diagnostics
    #

    print(
        "shape:",
        x_builder.shape
    )

    #
    # inspect final 20 channels
    #

    print()
    print("FINAL 20 CHANNEL MEANS")

    for idx in range(
        x_builder.shape[-1] - 20,
        x_builder.shape[-1]
    ):

        print(
            f"{idx:3d}",
            np.mean(
                x_builder[..., idx]
            )
        )

    #
    # location of hrrr channels
    #

    print()
    print("STATIC CHANNELS")

    print(
        "orig[-2] =",
        np.mean(
            hrrr_input[..., -2]
        )
    )

    print(
        "orig[-1] =",
        np.mean(
            hrrr_input[..., -1]
        )
    )

    #
    # verify expected locations
    #

    tail = x_builder[
        ...,
        -20:
    ]

    diff0 = np.min(
        np.abs(
            tail
            - np.mean(
                hrrr_input[..., -2]
            )
        )
    )

    diff1 = np.min(
        np.abs(
            tail
            - np.mean(
                hrrr_input[..., -1]
            )
        )
    )

    print()
    print(
        "closest match to orig[-2]:",
        float(diff0)
    )

    print(
        "closest match to orig[-1]:",
        float(diff1)
    )

print()
print("=" * 80)
print("DONE")
print("=" * 80)

