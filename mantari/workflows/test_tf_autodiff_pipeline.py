#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

import yaml
import numpy as np
import tensorflow as tf

import resnet

from mantari.full_latent_forecast_runtime_tf import (
    FullLatentForecastRuntimeTF,
)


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
# INPUT BUILDER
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

    model_input_hrrr = hrrr["model_input"]
    model_input_gfs = gfs["model_input"]

    predicted_channels = (
        len(hrrr["pl_vars"])
        * len(hrrr["levels"])
        + len(hrrr["sfc_vars"])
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

    return X.astype(np.float32)


# =====================================================
# MAIN
# =====================================================

def main():

    print()
    print("=" * 80)
    print("TF AUTODIFF PIPELINE TEST")
    print("=" * 80)

    cfg = load_config()

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )

    X = build_operational_input(
        cfg["hrrr_npz"],
        cfg["gfs_npz"],
    )

    #
    # Extract latent state and context
    #

    probe = tf.keras.Model(
        inputs=model.input,
        outputs=[

            model.get_layer(
                "processed_inputs"
            ).output,

            model.get_layer(
                "encoder_0_maxpooling"
            ).output,

            model.get_layer(
                "encoder_1_maxpooling"
            ).output,

            model.get_layer(
                "encoder_2_maxpooling"
            ).output,

            model.get_layer(
                "time_bn_relu_relu"
            ).output,

            model.get_layer(
                "diff_inputs_scaled"
            ).output,

            model.get_layer(
                "noised_input_slice"
            ).output,
        ],
    )

    (
        processed,
        skip0,
        skip1,
        latent,
        time_vec,
        diff_scaled,
        noised,
    ) = probe(
        X,
        training=False,
    )

    #
    # Important:
    # keep everything TensorFlow-native
    #

    latent = tf.Variable(
        latent,
        trainable=True,
        dtype=tf.float32,
    )

    state = {

        "processed":
            tf.identity(processed),

        "skip0":
            tf.identity(skip0),

        "skip1":
            tf.identity(skip1),

        "time_vec":
            tf.identity(time_vec),

        "diff_inputs_scaled":
            tf.identity(diff_scaled),

        "noised_input_slice":
            tf.identity(noised),
    }

    runtime = (
        FullLatentForecastRuntimeTF(
            model
        )
    )

    #
    # Autodiff
    #

    with tf.GradientTape() as tape:

        forecast = (
            runtime.forecast_only(
                latent,
                state,
            )
        )

        #
        # T2M channel
        #
        # Index 123 previously identified
        #

        t2m = forecast[
            ...,
            123
        ]

        #
        # Simple test loss
        #

        loss = tf.reduce_mean(
            t2m
        )

    grad = tape.gradient(
        loss,
        latent,
    )

    print()

    print(
        "loss:",
        float(loss)
    )

    print()

    print(
        "forecast shape:",
        forecast.shape
    )

    print()

    print(
        "gradient exists:",
        grad is not None
    )

    if grad is not None:

        grad_rms = tf.sqrt(
            tf.reduce_mean(
                grad ** 2
            )
        )

        grad_max = tf.reduce_max(
            tf.abs(
                grad
            )
        )

        print(
            "gradient rms:",
            float(
                grad_rms
            )
        )

        print(
            "gradient max:",
            float(
                grad_max
            )
        )

        if float(grad_rms) > 0:

            print()

            print(
                "PASS: AUTODIFF WORKS"
            )

        else:

            print()

            print(
                "WARNING: ZERO GRADIENT"
            )

    else:

        print()

        print(
            "FAIL: AUTODIFF BROKEN"
        )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
