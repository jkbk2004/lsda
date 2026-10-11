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

import resnet


# =====================================================
# SETTINGS
# =====================================================

EPS_FACTOR = 0.01

TOP_N = 20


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
# MAIN
# =====================================================

def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("RANK DECODER CHANNELS")
    print("=" * 80)

    #
    # Load model
    #

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    #
    # Load decoder tensors
    #

    decoder2 = np.load(
        EXPERIMENTS_DIR
        / "archive"
        / "decoder_2_recomp.npy"
    )

    time_embedding = np.load(
        EXPERIMENTS_DIR
        / "archive"
        / "time_embedding.npy"
    )

    #
    # Decoder replay
    #

    layer = model.get_layer(
        "output_refine_recomp"
    )

    decoder_head = tf.keras.Model(

        inputs=layer.input,

        outputs=layer.output,
    )

    baseline = (

        decoder_head(

            [
                decoder2,
                time_embedding,
            ],

            training=False,
        )

        .numpy()
    )

    print()

    print(
        "decoder:",
        decoder2.shape,
    )

    print(
        "output_refine:",
        baseline.shape,
    )

    nchan = decoder2.shape[-1]

    results = []

    #
    # Sweep decoder channels
    #

    for channel in range(
        nchan
    ):

        pert = decoder2.copy()

        eps = (

            decoder2[
                ...,
                channel
            ].std()

            *

            EPS_FACTOR
        )

        pert[
            ...,
            channel
        ] += eps

        output = (

            decoder_head(

                [
                    pert,
                    time_embedding,
                ],

                training=False,
            )

            .numpy()
        )

        diff = (
            output
            - baseline
        )

        rms = float(

            np.sqrt(

                np.mean(
                    diff ** 2
                )
            )
        )

        max_abs = float(
            np.abs(diff).max()
        )

        results.append(
            (
                channel,
                rms,
                max_abs,
            )
        )

        if channel % 20 == 0:

            print(
                f"{channel:03d} "
                f"RMS={rms:.6e}"
            )

    #
    # Sort
    #

    results = sorted(

        results,

        key=lambda x: x[1],

        reverse=True,
    )

    #
    # Report top channels
    #

    print()
    print("=" * 80)
    print("TOP CHANNELS")
    print("=" * 80)

    rows = []

    for rank, (
        channel,
        rms,
        max_abs,
    ) in enumerate(

        results[:TOP_N],

        start=1,
    ):

        rows.append(
            (
                rank,
                channel,
                rms,
                max_abs,
            )
        )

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

    #
    # Save CSV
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

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
