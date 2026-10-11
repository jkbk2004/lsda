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


def build_input(hrrr_npz, gfs_npz):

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
        (1, nlat, nlon, predicted_channels),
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
            model_input_hrrr[:,:,:,:predicted_channels],
            model_input_gfs[0:1,:,:,:],
            rand_channel,
            model_input_hrrr[:,:,:,predicted_channels:],
            date_channel,
            step_channel,
            lead_channel,
        ],
        axis=-1,
    )

    return X.astype(np.float32)


def main():

    cfg = load_config()

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )

    X = build_input(
        cfg["hrrr_npz"],
        cfg["gfs_npz"],
    )

    names = [
        "processed_inputs",
        "encoder_0_recomp",
        "encoder_0_maxpooling",
        "encoder_1_recomp",
        "encoder_1_maxpooling",
        "encoder_2_recomp",
        "encoder_2_maxpooling",
        "decoder_0_recomp",
        "decoder_1_recomp",
        "decoder_2_recomp",
        "output_refine_recomp",
        "shortcut_output",
        "unpadded_output",
    ]

    outputs = [
        model.get_layer(name).output
        for name in names
    ]

    probe = tf.keras.Model(
        inputs=model.input,
        outputs=outputs,
    )

    tensors = probe(
        X,
        training=False,
    )

    print()
    print("=" * 80)

    for name, tensor in zip(names, tensors):

        print(
            f"{name:30s}",
            tensor.shape,
        )

    print("=" * 80)


if __name__ == "__main__":
    main()
