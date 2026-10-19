#!/usr/bin/env python3

import yaml
import numpy as np
import tensorflow as tf

from mantari.common import TEST_CONFIG
from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

gfs_channels = gfs["model_input"].shape[-1]

static_channels = (
    hrrr["model_input"].shape[-1]
    - predicted_channels
)

state = ForecastStateTF(

    state_from_hour=tf.convert_to_tensor(
        hrrr["model_input"][
            ...,
            :predicted_channels
        ],
        dtype=tf.float32,
    ),

    forcing_input=tf.convert_to_tensor(
        gfs["model_input"],
        dtype=tf.float32,
    ),

    init_datetime=str(
        hrrr["init_datetime"]
    ),

    predicted_channels=predicted_channels,

    gfs_channels=gfs_channels,

    static_channels=static_channels,

    static_fields=tf.convert_to_tensor(
        hrrr["model_input"][
            ...,
            predicted_channels:
        ],
        dtype=tf.float32,
    ),
)

builder = InputBuilderTF()

for lead in [1, 2, 3]:

    X = builder.build_input(
        state,
        lead,
    )

    print()
    print("=" * 80)
    print(f"HOUR {lead}")
    print("=" * 80)

    forcing = X[
        ...,
        predicted_channels:
        predicted_channels + gfs_channels
    ]

    print(
        "forcing mean:",
        float(tf.reduce_mean(forcing))
    )

    print(
        "forcing std:",
        float(tf.math.reduce_std(forcing))
    )

    print(
        "step mean:",
        float(
            tf.reduce_mean(
                X[..., -2]
            )
        )
    )

    print(
        "lead mean:",
        float(
            tf.reduce_mean(
                X[..., -1]
            )
        )
    )

    print()
    print("tail channels")

    for idx in range(
        X.shape[-1] - 10,
        X.shape[-1]
    ):

        print(
            idx,
            float(
                tf.reduce_mean(
                    X[..., idx]
                )
            )
        )

print()
print("=" * 80)
print("ORIGINAL HRRR FINAL CHANNELS")
print("=" * 80)

print(
    "orig[-2] mean:",
    np.mean(
        hrrr["model_input"][..., -2]
    )
)

print(
    "orig[-1] mean:",
    np.mean(
        hrrr["model_input"][..., -1]
    )
)

print("static_fields shape:",
      state.static_fields.shape)

for i in range(state.static_fields.shape[-1]):

    print(
        i,
        float(
            tf.reduce_mean(
                state.static_fields[..., i]
            )
        )
    )
