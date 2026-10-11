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

import resnet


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
# BUILD OPERATIONAL INPUT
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

        len(
            hrrr["pl_vars"]
        )

        *

        len(
            hrrr["levels"]
        )

        +

        len(
            hrrr["sfc_vars"]
        )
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
# MAIN
# =====================================================

def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("CHECK OUTPUT_CAST")
    print("=" * 80)

    # -------------------------------------------------
    # Load model
    # -------------------------------------------------

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    # -------------------------------------------------
    # Build operational input
    # -------------------------------------------------

    X = build_operational_input(

        cfg["hrrr_npz"],

        cfg["gfs_npz"],
    )

    print()
    print(
        "input shape:",
        X.shape,
    )

    # -------------------------------------------------
    # Probe
    # -------------------------------------------------

    probe = tf.keras.Model(

        inputs=model.input,

        outputs=[

            model.get_layer(
                "output_refine_recomp"
            ).output,

            model.get_layer(
                "output_cast"
            ).output,
        ],
    )

    output_refine, output_cast = (

        probe(
            X,
            training=False,
        )
    )

    output_refine = (
        output_refine.numpy()
    )

    output_cast = (
        output_cast.numpy()
    )

    # -------------------------------------------------
    # Compare
    # -------------------------------------------------

    diff = (
        output_cast
        - output_refine
    )

    rmse = np.sqrt(
        np.mean(
            diff ** 2
        )
    )

    max_abs = np.max(
        np.abs(diff)
    )

    mean_diff = np.mean(
        diff
    )

    print()
    print("=" * 80)
    print("STATS")
    print("=" * 80)

    print(
        "output_refine shape:",
        output_refine.shape,
    )

    print(
        "output_cast shape:",
        output_cast.shape,
    )

    print()

    print(
        "RMSE:",
        float(rmse),
    )

    print(
        "MAX ABS:",
        float(max_abs),
    )

    print(
        "MEAN DIFF:",
        float(mean_diff),
    )

    print(
        "N NONZERO:",
        int(
            np.count_nonzero(
                diff
            )
        ),
    )

    print(
        "DIFF STD:",
        float(
            diff.std()
        )
    )

    if max_abs == 0:

        print()
        print(
            "output_cast appears to be identity."
        )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


# =====================================================
# ENTRY
# =====================================================

if __name__ == "__main__":
    main()
