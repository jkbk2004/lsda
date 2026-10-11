#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

import yaml
import numpy as np
import tensorflow as tf

import resnet

from mantari.encoder_runtime import EncoderRuntime
from mantari.decoder_runtime import DecoderRuntime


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

    return X.astype(np.float32)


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

    print()
    print("=" * 80)
    print("ENCODER TEST")
    print("=" * 80)

    encoder = EncoderRuntime(
        model
    )

    latent = encoder.encode(
        X
    )

    print(
        "latent shape:",
        latent.shape,
    )

    print(
        "latent mean:",
        float(latent.mean())
    )

    print(
        "latent std:",
        float(latent.std())
    )

    print()
    print("=" * 80)
    print("DECODER BUILD")
    print("=" * 80)

    decoder = DecoderRuntime(
        model
    )

    print(
        "decoder model built"
    )

    print()
    print("=" * 80)
    print("DECODER RUN")
    print("=" * 80)

    forecast = decoder.decode(
        latent
    )

    print(
        "forecast shape:",
        forecast.shape,
    )

    print(
        "forecast mean:",
        float(
            forecast.mean()
        )
    )

    print(
        "forecast std:",
        float(
            forecast.std()
        )
    )

    print()

    print(
        "forecast min:",
        float(
            forecast.min()
        )
    )

    print(
        "forecast max:",
        float(
            forecast.max()
        )
    )

    print()
    print("=" * 80)
    print("SUCCESS")
    print("=" * 80)


if __name__ == "__main__":
    main()
