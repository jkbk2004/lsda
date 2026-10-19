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
        hrrr["model_input"][..., :predicted_channels],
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
        hrrr["model_input"][..., predicted_channels:],
        dtype=tf.float32,
    ),
)

builder = InputBuilderTF()

X1 = builder.build_input(state, 1).numpy()
X2 = builder.build_input(state, 2).numpy()
X3 = builder.build_input(state, 3).numpy()

for name, a, b in [
    ("1->2", X1, X2),
    ("2->3", X2, X3),
    ("1->3", X1, X3),
]:

    diff = a - b

    rmse = np.sqrt(
        np.mean(diff**2)
    )

    print()
    print(name)

    print(
        "RMSE:",
        rmse,
    )

    channel_rmse = np.sqrt(
        np.mean(
            diff**2,
            axis=(0,1,2),
        )
    )

    worst = np.argsort(channel_rmse)[-20:]

    print("worst channels:")

    for idx in worst:

        print(
            idx,
            channel_rmse[idx]
        )
