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


def load_config():

    with open(TEST_CONFIG) as f:
        return yaml.safe_load(f)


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

    model_input_hrrr = hrrr["model_input"]
    model_input_gfs = gfs["model_input"]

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

    probe = tf.keras.Model(

        inputs=model.input,

        outputs=[

            model.get_layer(
                "output_refine_recomp"
            ).output,

            model.get_layer(
                "diff_inputs_scaled"
            ).output,

            model.get_layer(
                "noised_input_slice"
            ).output,

            model.get_layer(
                "shortcut_output"
            ).output,

            model.get_layer(
                "unpadded_output"
            ).output,
        ],
    )

    (
        output_refine,
        diff_scaled,
        noised,
        shortcut_output,
        unpadded_output,
    ) = probe(
        X,
        training=False,
    )

    output_refine = output_refine.numpy()
    diff_scaled = diff_scaled.numpy()
    noised = noised.numpy()
    shortcut_output = shortcut_output.numpy()
    unpadded_output = unpadded_output.numpy()

    print()
    print("output_refine_recomp")
    print(output_refine.shape)

    print()
    print("diff_inputs_scaled")
    print(diff_scaled.shape)

    print()
    print("noised_input_slice")
    print(noised.shape)

    print()
    print("shortcut_output")
    print(shortcut_output.shape)

    print()
    print("unpadded_output")
    print(unpadded_output.shape)

    reconstructed = (
        output_refine
        +
        diff_scaled
        +
        noised
    )

    print()
    print("reconstructed_shortcut")
    print(reconstructed.shape)

    rmse = np.sqrt(
        np.mean(
            (
                reconstructed
                -
                shortcut_output
            ) ** 2
        )
    )

    print()
    print(
        "shortcut RMSE:",
        float(rmse)
    )


if __name__ == "__main__":
    main()
