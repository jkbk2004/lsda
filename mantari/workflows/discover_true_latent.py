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
# METRICS
# =====================================================

def compare(
    reference,
    test,
):

    diff = (
        test
        - reference
    )

    rmse = np.sqrt(
        np.mean(
            diff ** 2
        )
    )

    corr = np.corrcoef(
        reference.ravel(),
        test.ravel(),
    )[0, 1]

    return (
        float(rmse),
        float(corr),
    )


# =====================================================
# MAIN
# =====================================================

def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("DISCOVER TRUE LATENT")
    print("=" * 80)

    latent_reference = np.load(
        EXPERIMENTS_DIR
        / "latent"
        / "latent_background.npy"
    )

    print()
    print(
        "reference latent:",
        latent_reference.shape,
    )

    X = build_operational_input(

        cfg["hrrr_npz"],

        cfg["gfs_npz"],
    )

    print(
        "operational input:",
        X.shape,
    )

    print()
    print(
        "Loading model..."
    )

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    print(
        "SUCCESS"
    )

    candidates = []

    for layer in model.layers:

        name = layer.name.lower()

        if (

            "encoder" in name

            or

            "processor" in name

            or

            "maxpool" in name

        ):

            if hasattr(
                layer,
                "output_shape",
            ):

                candidates.append(
                    layer
                )

    outputs = [
        layer.output
        for layer in candidates
    ]

    probe = tf.keras.Model(

        inputs=
            model.input,

        outputs=
            outputs,
    )

    tensors = probe(
        X,
        training=False,
    )

    results = []

    for layer, tensor in zip(
        candidates,
        tensors,
    ):

        arr = tensor.numpy()

        #
        # NHWC
        #

        if (
            arr.shape
            ==
            latent_reference.shape
        ):

            rmse, corr = compare(

                latent_reference,

                arr,
            )

            results.append(

                (
                    layer.name,
                    "NHWC",
                    corr,
                    rmse,
                    arr.shape,
                )
            )

        #
        # NCHW
        #

        if (
            len(arr.shape)
            == 4
        ):

            if (
                arr.shape[1]
                == 256
            ):

                arr2 = np.transpose(

                    arr,

                    (0, 2, 3, 1),
                )

                if (
                    arr2.shape
                    ==
                    latent_reference.shape
                ):

                    rmse, corr = compare(

                        latent_reference,

                        arr2,
                    )

                    results.append(

                        (
                            layer.name,
                            "NCHW->NHWC",
                            corr,
                            rmse,
                            arr2.shape,
                        )
                    )

    #
    # rank
    #

    results = sorted(

        results,

        key=lambda x: x[2],

        reverse=True,
    )

    print()
    print("=" * 80)
    print("TOP LATENT CANDIDATES")
    print("=" * 80)

    for rank, (
        name,
        layout,
        corr,
        rmse,
        shape,
    ) in enumerate(
        results[:20],
        start=1,
    ):

        print()

        print(
            f"{rank:02d}",
            name,
        )

        print(
            "shape:",
            shape,
        )

        print(
            "layout:",
            layout,
        )

        print(
            "corr:",
            corr,
        )

        print(
            "rmse:",
            rmse,
        )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
