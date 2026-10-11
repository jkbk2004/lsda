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
# OPERATIONAL INPUT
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

    pl_vars = hrrr[
        "pl_vars"
    ]

    sfc_vars = hrrr[
        "sfc_vars"
    ]

    levels = hrrr[
        "levels"
    ]

    predicted_channels = (
        len(pl_vars)
        * len(levels)
        + len(sfc_vars)
    )

    nlat = (
        model_input_hrrr.shape[1]
    )

    nlon = (
        model_input_hrrr.shape[2]
    )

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
# STATS
# =====================================================

def compare(
    reference,
    test,
):

    diff = (
        test
        - reference
    )

    rmse = float(
        np.sqrt(
            np.mean(
                diff ** 2
            )
        )
    )

    corr = float(
        np.corrcoef(
            reference.ravel(),
            test.ravel(),
        )[0, 1]
    )

    return rmse, corr


# =====================================================
# MAIN
# =====================================================

def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("EXTRACT OPERATIONAL BOTTLENECK")
    print("=" * 80)

    # -------------------------------------------------
    # Reference latent
    # -------------------------------------------------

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

    # -------------------------------------------------
    # Input
    # -------------------------------------------------

    X = build_operational_input(

        cfg["hrrr_npz"],

        cfg["gfs_npz"],
    )

    print(
        "operational input:",
        X.shape,
    )

    # -------------------------------------------------
    # Model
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
    # Candidate layers
    # -------------------------------------------------

    candidates = []

    for layer in model.layers:

        lname = layer.name.lower()

        if (

            "maxpool" in lname

            or

            "processor" in lname

            or

            "encoder" in lname

        ):

            candidates.append(
                layer.name
            )

    outputs = []

    for layer_name in candidates:

        try:

            outputs.append(

                model.get_layer(
                    layer_name
                ).output
            )

        except Exception:

            pass

    probe = tf.keras.Model(

        inputs=model.input,

        outputs=outputs,
    )

    tensors = probe(
        X,
        training=False,
    )

    # -------------------------------------------------
    # Compare
    # -------------------------------------------------

    matches = []

    for name, tensor in zip(
        candidates,
        tensors,
    ):

        arr = tensor.numpy()

        # NHWC direct

        if (
            arr.shape
            ==
            latent_reference.shape
        ):

            rmse, corr = compare(

                latent_reference,

                arr,
            )

            matches.append(

                (
                    name,
                    "NHWC",
                    rmse,
                    corr,
                )
            )

        # NCHW -> NHWC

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

                    matches.append(

                        (
                            name,
                            "NCHW->NHWC",
                            rmse,
                            corr,
                        )
                    )

    # -------------------------------------------------
    # Rank
    # -------------------------------------------------

    matches = sorted(

        matches,

        key=lambda x: x[3],

        reverse=True,
    )

    print()
    print("=" * 80)
    print("TOP MATCHES")
    print("=" * 80)

    for rank, (
        name,
        layout,
        rmse,
        corr,
    ) in enumerate(
        matches[:20],
        start=1,
    ):

        print()

        print(
            f"{rank:02d}",
            name,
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
