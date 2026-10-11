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

from mantari.fcst_emulator import (
    ForecastEmulator,
)


# =====================================================
# SETTINGS
# =====================================================

CHANNEL = 0

EPS_FACTOR = 0.01

PATCH_RADIUS = 2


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
# PLOT
# =====================================================

def save_t2m_plot(
    baseline,
    perturbed,
):

    diff = (
        perturbed
        - baseline
    )

    vmax = np.max(
        np.abs(diff)
    )

    fig = plt.figure(
        figsize=(15, 5)
    )

    ax1 = fig.add_subplot(
        131
    )

    im = ax1.imshow(
        baseline,
        origin="lower",
    )

    ax1.set_title(
        "Baseline T2M"
    )

    plt.colorbar(
        im,
        ax=ax1,
    )

    ax2 = fig.add_subplot(
        132
    )

    im = ax2.imshow(
        perturbed,
        origin="lower",
    )

    ax2.set_title(
        "Perturbed T2M"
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
        "ΔT2M"
    )

    plt.colorbar(
        im,
        ax=ax3,
    )

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        / "decoder2_t2m_response.png"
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

    print()
    print("=" * 80)
    print("DECODER2 → T2M SENSITIVITY")
    print("=" * 80)

    #
    # Load cached tensors produced by
    # dump_decoder_inputs.py
    #

    decoder2 = np.load(
        EXPERIMENTS_DIR
        / "archive"
        / "decoder_2_recomp.npy"
    )

    time_embedding = np.load(
        EXPERIMENTS_DIR
        / "archive"
        / "time_embedding.npy"
    )

    diff_scaled = np.load(
        EXPERIMENTS_DIR
        / "archive"
        / "diff_inputs_scaled.npy"
    )

    noised = np.load(
        EXPERIMENTS_DIR
        / "archive"
        / "noised_input_slice.npy"
    )

    print()

    print(
        "decoder2:",
        decoder2.shape,
    )

    print(
        "time:",
        time_embedding.shape,
    )

    # -------------------------------------------------
    # Load operational model
    # -------------------------------------------------

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    #
    # Proven submodel:
    #
    # decoder_2_recomp + time
    #      ↓
    # output_refine_recomp
    #

    layer = model.get_layer(
        "output_refine_recomp"
    )

    decoder_model = tf.keras.Model(

        inputs=layer.input,

        outputs=layer.output,
    )

    # -------------------------------------------------
    # Baseline
    # -------------------------------------------------

    output_refine_0 = (

        decoder_model(

            [
                decoder2,
                time_embedding,
            ],

            training=False,
        )

        .numpy()
    )

    shortcut0 = (

        output_refine_0

        +

        diff_scaled

        +

        noised
    )

    #
    # UnpadLayer
    #
    # 272×248
    #   ↓
    # 267×247
    #

    forecast0 = shortcut0[
        :,
        3:-2,
        1:,
        :
    ]

    # -------------------------------------------------
    # Perturb decoder state
    # -------------------------------------------------

    decoder2_pert = (
        decoder2.copy()
    )

    eps = (

        decoder2[
            ...,
            CHANNEL
        ].std()

        *

        EPS_FACTOR
    )

    H = decoder2.shape[1]
    W = decoder2.shape[2]

    cy = H // 2
    cx = W // 2

    decoder2_pert[
        0,
        cy-PATCH_RADIUS:cy+PATCH_RADIUS,
        cx-PATCH_RADIUS:cx+PATCH_RADIUS,
        CHANNEL,
    ] += eps

    print()

    print(
        "channel:",
        CHANNEL,
    )

    print(
        "epsilon:",
        float(eps),
    )

    # -------------------------------------------------
    # Recompute decoder output
    # -------------------------------------------------

    output_refine_1 = (

        decoder_model(

            [
                decoder2_pert,
                time_embedding,
            ],

            training=False,
        )

        .numpy()
    )

    shortcut1 = (

        output_refine_1

        +

        diff_scaled

        +

        noised
    )

    forecast1 = shortcut1[
        :,
        3:-2,
        1:,
        :
    ]

    print()

    print(
        "forecast0:",
        forecast0.shape,
    )

    print(
        "forecast1:",
        forecast1.shape,
    )

    # -------------------------------------------------
    # Physical fields
    # -------------------------------------------------

    cfg = load_config()

    emulator = ForecastEmulator(
        cfg["hrrr_npz"]
    )

    ds0 = emulator.run(
        forecast0
    )

    ds1 = emulator.run(
        forecast1
    )

    t2m0 = np.squeeze(
        ds0["T2M"].values
    )

    t2m1 = np.squeeze(
        ds1["T2M"].values
    )

    diff = (
        t2m1
        - t2m0
    )

    print()

    print(
        "ΔT2M mean:",
        float(
            diff.mean()
        )
    )

    print(
        "ΔT2M std:",
        float(
            diff.std()
        )
    )

    print(
        "ΔT2M max abs:",
        float(
            np.abs(diff).max()
        )
    )

    save_t2m_plot(
        t2m0,
        t2m1,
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
