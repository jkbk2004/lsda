#!/usr/bin/env python3

import yaml
import numpy as np
import tensorflow as tf

from mantari.common import TEST_CONFIG
from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF
from mantari.time_encoding_tf import build_date_encoding


def channel_report(diff):

    errs = []

    for c in range(diff.shape[-1]):

        err = np.max(
            np.abs(diff[..., c])
        )

        errs.append((err, c))

    errs.sort(
        reverse=True,
        key=lambda x: x[0],
    )

    print()
    print("=" * 80)
    print("TOP CHANNEL ERRORS")
    print("=" * 80)

    for err, c in errs[:40]:

        print(
            f"{c:3d} "
            f"{err:.8f}"
        )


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

rollout_hour = 6

for hour in [1, 2, 3]:

    print()
    print("#" * 80)
    print(f"HOUR {hour}")
    print("#" * 80)

    #
    # Mantari tensor
    #
    x_tf = builder.build_input(
        state,
        hour,
    ).numpy()

    #
    # Operational reconstruction
    #
    step = hour

    forcing_idx = hour - 1

    forcing = gfs_input[
        forcing_idx:forcing_idx + 1
    ]

    date_encoding = (
        build_date_encoding(
            str(
                hrrr["init_datetime"]
            ),
            hour,
            x_tf.shape[1],
            x_tf.shape[2],
        ).numpy()
    )

    lead_encoding = np.full(
        (
            1,
            x_tf.shape[1],
            x_tf.shape[2],
            1,
        ),
        step / rollout_hour,
        dtype=np.float32,
    )

    #
    # Operational X_base
    #
    diffusion = np.ones(
        (
            1,
            x_tf.shape[1],
            x_tf.shape[2],
            predicted_channels,
        ),
        dtype=np.float32,
    )

    op_x_member = np.concatenate(
        [
            hrrr_input[
                ...,
                :predicted_channels
            ],
            forcing,
            diffusion,
            hrrr_input[
                ...,
                predicted_channels:
            ],
            date_encoding,
            np.ones(
                (
                    1,
                    x_tf.shape[1],
                    x_tf.shape[2],
                    1,
                ),
                dtype=np.float32,
            ),
            lead_encoding,
        ],
        axis=-1,
    )

    print(
        "tf shape:",
        x_tf.shape,
    )

    print(
        "op shape:",
        op_x_member.shape,
    )

    diff = x_tf - op_x_member

    rmse = np.sqrt(
        np.mean(diff ** 2)
    )

    maxabs = np.max(
        np.abs(diff)
    )

    print()
    print(
        "RMSE  =",
        rmse,
    )

    print(
        "MAXABS=",
        maxabs,
    )

    channel_report(diff)

    np.save(
        f"tf_x_member_f{hour:d}.npy",
        x_tf,
    )

    np.save(
        f"op_x_member_f{hour:02d}.npy",
        op_x_member,
    )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
