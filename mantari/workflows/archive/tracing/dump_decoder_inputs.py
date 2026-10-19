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

    model_input_hrrr = (
        hrrr["model_input"]
    )

    model_input_gfs = (
        gfs["model_input"]
    )

    predicted_channels = (

        len(hrrr["pl_vars"])
        *
        len(hrrr["levels"])

        +

        len(hrrr["sfc_vars"])
    )

    nlat = model_input_hrrr.shape[1]
    nlon = model_input_hrrr.shape[2]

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
        (1, nlat, nlon, 7),
        dtype=np.float32,
    )

    step_channel = np.ones(
        (1, nlat, nlon, 1),
        dtype=np.float32,
    )

    lead_channel = np.ones(
        (1, nlat, nlon, 1),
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
# HELPERS
# =====================================================

def describe(
    name,
    arr,
):

    print()
    print(name)

    print(
        "shape:",
        arr.shape,
    )

    print(
        "mean:",
        float(arr.mean()),
    )

    print(
        "std:",
        float(arr.std()),
    )

    print(
        "min:",
        float(arr.min()),
    )

    print(
        "max:",
        float(arr.max()),
    )


# =====================================================
# MAIN
# =====================================================

def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("DUMP DECODER INPUTS")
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

    print()
    print(
        "model loaded"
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
        "operational input:",
        X.shape,
    )

    # -------------------------------------------------
    # Extract tensors
    # -------------------------------------------------

    probe = tf.keras.Model(

        inputs=model.input,

        outputs=[

            model.get_layer(
                "decoder_2_recomp"
            ).output,

            model.get_layer(
                "time_bn_relu_relu"
            ).output,

            model.get_layer(
                "output_refine_recomp"
            ).output,
        ],
    )

    outputs = probe(
        X,
        training=False,
    )

    decoder2 = (
        outputs[0]
        .numpy()
    )

    time_embedding = (
        outputs[1]
        .numpy()
    )

    output_refine = (
        outputs[2]
        .numpy()
    )

    # -------------------------------------------------
    # Diagnostics
    # -------------------------------------------------

    print()
    print("=" * 80)
    print("TENSORS")
    print("=" * 80)

    describe(
        "decoder_2_recomp",
        decoder2,
    )

    describe(
        "time_bn_relu_relu",
        time_embedding,
    )

    describe(
        "output_refine_recomp",
        output_refine,
    )

    # -------------------------------------------------
    # Save
    # -------------------------------------------------

    outdir = (
        EXPERIMENTS_DIR
        / "archive"
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    decoder_file = (
        outdir
        / "decoder_2_recomp.npy"
    )

    time_file = (
        outdir
        / "time_embedding.npy"
    )

    output_refine_file = (
        outdir
        / "output_refine_recomp.npy"
    )

    np.save(
        decoder_file,
        decoder2,
    )

    np.save(
        time_file,
        time_embedding,
    )

    np.save(
        output_refine_file,
        output_refine,
    )

    print()
    print("=" * 80)
    print("SAVED")
    print("=" * 80)

    print(
        decoder_file
    )

    print(
        time_file
    )

    print(
        output_refine_file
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
