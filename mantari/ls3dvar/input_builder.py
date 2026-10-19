from datetime import timedelta

import numpy as np
import pandas as pd
import tensorflow as tf

from mantari.ls3dvar.time_features import (
    build_temporal_encodings,
)


def build_operational_input(
    hrrr,
    gfs,
    lead_hour=1,
    member=0,
):
    """
    Build an operational-style fcst.py input tensor.

    Layout:

        predicted_state       138
        forcing                42
        diffusion_channels    138
        static                  2
        date                    7
        step                    1
        lead                    1

        total = 329
    """

    model_input_hrrr = hrrr["model_input"]
    model_input_gfs = gfs["model_input"]

    predicted_channels = (
        len(hrrr["pl_vars"])
        * len(hrrr["levels"])
        + len(hrrr["sfc_vars"])
    )

    nlat = model_input_hrrr.shape[1]
    nlon = model_input_hrrr.shape[2]

    #
    # operational valid time
    #
    init_time = pd.to_datetime(
        str(hrrr["init_datetime"])
    )

    valid_time = (
        init_time
        + timedelta(hours=lead_hour)
    )

    (
        date_encoding,
        step_encoding,
        lead_encoding,
    ) = build_temporal_encodings(
        valid_time=valid_time,
        lead_hour=lead_hour,
        nlat=nlat,
        nlon=nlon,
    )

    #
    # operational member anchor
    #
    # matches WeatherForecaster.__init__()
    #
    diffusion_channels = (
        tf.random.stateless_normal(
            shape=(
                1,
                nlat,
                nlon,
                predicted_channels,
            ),
            seed=[member, 0],
            dtype=tf.float32,
        )
        .numpy()
    )

    X = np.concatenate(
        [
            #
            # predicted state
            #
            model_input_hrrr[
                ...,
                :predicted_channels
            ],

            #
            # forcing
            #
            model_input_gfs[
                0:1
            ],

            #
            # diffusion state
            #
            diffusion_channels,

            #
            # static fields
            #
            model_input_hrrr[
                ...,
                predicted_channels:
            ],

            #
            # date encoding
            #
            date_encoding,

            #
            # step encoding
            #
            step_encoding,

            #
            # lead encoding
            #
            lead_encoding,
        ],
        axis=-1,
    ).astype(np.float32)

    return X
