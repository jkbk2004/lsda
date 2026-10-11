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
import matplotlib.pyplot as plt

import resnet


# =====================================================
# SETTINGS
# =====================================================

LAYER = "output_refine_recomp"

EPS_FACTOR = 0.01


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
# PLOTTING
# =====================================================

def save_plot(
    baseline,
    perturbed,
):

    diff = perturbed - baseline

    vmax = np.max(
        np.abs(diff)
    )

    fig = plt.figure(
        figsize=(15, 5)
    )

    ax1 = fig.add_subplot(131)

    im = ax1.imshow(
        baseline,
        origin="lower",
    )

    ax1.set_title(
        "Baseline"
    )

    plt.colorbar(
        im,
        ax=ax1,
    )

    ax2 = fig.add_subplot(132)

    im = ax2.imshow(
        perturbed,
        origin="lower",
    )

    ax2.set_title(
        "Perturbed"
    )

    plt.colorbar(
        im,
        ax=ax2,
    )

    ax3 = fig.add_subplot(
        133
    )

    im = ax3.imshow(
        diff,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )

    ax3.set_title(
        "Difference"
    )

    plt.colorbar(
        im,
        ax=ax3,
    )

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        / f"{LAYER}_injection.png"
    )

    plt.savefig(
        outfile,
        dpi=150,
    )

    plt.close()

    print(outfile)


# =====================================================
# MAIN
# =====================================================

def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("DECODER INJECTION TEST")
    print("=" * 80)

    X = build_operational_input(

        cfg["hrrr_npz"],

        cfg["gfs_npz"],
    )

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    layer = model.get_layer(
        LAYER
    )

    probe = tf.keras.Model(

        inputs=model.input,

        outputs=layer.output,
    )

    baseline = (
        probe(
            X,
            training=False,
        )
        .numpy()
    )

    eps = (
        baseline.std()
        * EPS_FACTOR
    )

    perturbed = (
        baseline
        + eps
    )

    diff = (
        perturbed
        - baseline
    )

    print()

    print(
        "layer:",
        LAYER,
    )

    print(
        "shape:",
        baseline.shape,
    )

    print(
        "mean:",
        float(
            baseline.mean()
        )
    )

    print(
        "std:",
        float(
            baseline.std()
        )
    )

    print(
        "epsilon:",
        float(eps)
    )

    print()

    print(
        "diff mean:",
        float(
            diff.mean()
        )
    )

    print(
        "diff std:",
        float(
            diff.std()
        )
    )

    print(
        "diff max abs:",
        float(
            np.abs(diff).max()
        )
    )

    save_plot(

        baseline[
            0,
            :,
            :,
            0,
        ],

        perturbed[
            0,
            :,
            :,
            0,
        ],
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
