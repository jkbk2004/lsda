#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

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


def summary(name, arr):

    print()

    print(name)

    print(
        "  shape :",
        arr.shape,
    )

    print(
        "  mean  :",
        float(arr.mean())
    )

    print(
        "  std   :",
        float(arr.std())
    )

    print(
        "  min   :",
        float(arr.min())
    )

    print(
        "  max   :",
        float(arr.max())
    )


def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("LOAD MODEL")
    print("=" * 80)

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
                "unpadded_output"
            ).output,
        ],
    )

    (
        processed,
        skip0,
        skip1,
        latent,
        forecast,
    ) = probe(
        X,
        training=False,
    )

    processed = processed.numpy()
    skip0 = skip0.numpy()
    skip1 = skip1.numpy()
    latent = latent.numpy()
    forecast = forecast.numpy()

    print()
    print("=" * 80)
    print("ANALYSIS STATE")
    print("=" * 80)

    summary(
        "processed_inputs",
        processed,
    )

    summary(
        "encoder_0_maxpooling",
        skip0,
    )

    summary(
        "encoder_1_maxpooling",
        skip1,
    )

    summary(
        "latent",
        latent,
    )

    summary(
        "forecast",
        forecast,
    )

    print()
    print("=" * 80)
    print("EXPECTED DECODER INPUTS")
    print("=" * 80)

    print(
        "processed_inputs:",
        processed.shape,
    )

    print(
        "encoder_0_maxpooling:",
        skip0.shape,
    )

    print(
        "encoder_1_maxpooling:",
        skip1.shape,
    )

    print(
        "latent:",
        latent.shape,
    )

    print()

    print(
        "These four tensors are sufficient "
        "to reconstruct forecast output once "
        "decoder_runtime is rebuilt."
    )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
