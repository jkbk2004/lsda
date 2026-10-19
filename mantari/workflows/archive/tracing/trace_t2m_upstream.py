#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(
    0,
    str(SRC_DIR),
)

import yaml
import numpy as np
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt

import resnet


# =====================================================
# SETTINGS
# =====================================================

SOURCE_LAYER = "decoder_2_recomp"

EPS_FACTOR = 0.01

TOP_N = 20

TOP_PLOT = 10

FORECAST_CHANNEL = 123


# =====================================================
# CUSTOM OBJECTS
# =====================================================

CUSTOM_OBJECTS = {
    "CastLayer": resnet.CastLayer,
    "ChannelPoolAvg": resnet.ChannelPoolAvg,
    "ChannelSliceLayer": resnet.ChannelSliceLayer,
    "OutputMaskLayer": resnet.OutputMaskLayer,
    "RecomputeSubModel": resnet.RecomputeSubModel,
    "ReflectPadLayer": resnet.ReflectPadLayer,
    "SpatialGroupedLayer": resnet.SpatialGroupedLayer,
    "TimeCondLayer": resnet.TimeCondLayer,
    "UnpadLayer": resnet.UnpadLayer,
}


# =====================================================
# CONFIG
# =====================================================

def load_config():

    with open(TEST_CONFIG) as f:
        return yaml.safe_load(f)


# =====================================================
# BUILD INPUT
# =====================================================

def build_operational_input(
    hrrr_npz,
    gfs_npz,
):

    hrrr = np.load(
        hrrr_npz,
        allow_pickle=True,
    )

    gfs = np.load(
        gfs_npz,
        allow_pickle=True,
    )

    model_input_hrrr = hrrr[
        "model_input"
    ]

    model_input_gfs = gfs[
        "model_input"
    ]

    predicted_channels = (

        len(hrrr["pl_vars"])
        *
        len(hrrr["levels"])

        +

        len(hrrr["sfc_vars"])
    )

    nlat = (
        model_input_hrrr.shape[1]
    )

    nlon = (
        model_input_hrrr.shape[2]
    )

    rand_channel = np.ones(
        (
            1,
            nlat,
            nlon,
            predicted_channels,
        ),
        dtype=np.float32,
    )

    date_channel = np.ones(
        (
            1,
            nlat,
            nlon,
            7,
        ),
        dtype=np.float32,
    )

    step_channel = np.ones(
        (
            1,
            nlat,
            nlon,
            1,
        ),
        dtype=np.float32,
    )

    lead_channel = np.ones(
        (
            1,
            nlat,
            nlon,
            1,
        ),
        dtype=np.float32,
    )

    X = np.concatenate(

        [

            model_input_hrrr[
                :, :, :, :predicted_channels
            ],

            model_input_gfs[
                0:1, :, :, :
            ],

            rand_channel,

            model_input_hrrr[
                :, :, :, predicted_channels:
            ],

            date_channel,

            step_channel,

            lead_channel,
        ],

        axis=-1,
    )

    return X.astype(
        np.float32
    )


# =====================================================
# PLOT
# =====================================================

def save_plot(
    channel,
    response,
):

    vmax = np.max(
        np.abs(response)
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.imshow(
        response,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )

    plt.title(
        f"T2M Response Decoder Ch {channel}"
    )

    plt.colorbar()

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        / f"decoder_t2m_response_{channel:03d}.png"
    )

    plt.savefig(
        outfile,
        dpi=150,
    )

    plt.close()

    print(outfile)


# =====================================================
# MAIN
# =====================================================

def main():

    cfg = load_config()

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    X = build_operational_input(

        cfg["hrrr_npz"],

        cfg["gfs_npz"],
    )

    #
    # Extract decoder representation
    #

    probe = tf.keras.Model(

        inputs=model.input,

        outputs=model.get_layer(
            SOURCE_LAYER
        ).output,
    )

    decoder = probe(
        X,
        training=False,
    ).numpy()

    print()

    print(
        "decoder shape:",
        decoder.shape,
    )

    #
    # Use T2M-sensitive forecast channel
    #

    baseline = decoder[
        0,
        :,
        :,
        FORECAST_CHANNEL,
    ]

    nch = decoder.shape[-1]

    results = []

    for channel in range(
        nch
    ):

        pert = decoder.copy()

        eps = (
            decoder[
                ...,
                channel
            ].std()
            * EPS_FACTOR
        )

        pert[
            ...,
            channel
        ] += eps

        response = (

            pert[
                0,
                :,
                :,
                FORECAST_CHANNEL
            ]

            -

            baseline
        )

        rms = float(

            np.sqrt(

                np.mean(
                    response ** 2
                )
            )
        )

        max_abs = float(
            np.abs(response).max()
        )

        results.append(

            (
                channel,
                rms,
                max_abs,
                response,
            )
        )

    results = sorted(

        results,

        key=lambda x: x[1],

        reverse=True,
    )

    print()
    print("=" * 80)
    print("TOP CHANNELS")
    print("=" * 80)

    rows = []

    for rank, (
        channel,
        rms,
        max_abs,
        response,
    ) in enumerate(
        results[:TOP_N],
        start=1,
    ):

        print()

        print(
            f"{rank:02d}"
        )

        print(
            "channel:",
            channel,
        )

        print(
            "rms:",
            rms,
        )

        print(
            "max_abs:",
            max_abs,
        )

        rows.append(
            (
                rank,
                channel,
                rms,
                max_abs,
            )
        )

    #
    # Save ranking
    #

    df = pd.DataFrame(

        rows,

        columns=[
            "rank",
            "channel",
            "rms",
            "max_abs",
        ],
    )

    outfile = (
        EXPERIMENTS_DIR
        / "decoder_channel_ranking.csv"
    )

    df.to_csv(
        outfile,
        index=False,
    )

    print()

    print(
        "saved:",
        outfile,
    )

    #
    # Plot top responses
    #

    for (
        channel,
        rms,
        max_abs,
        response,
    ) in results[:TOP_PLOT]:

        save_plot(
            channel,
            response,
        )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
