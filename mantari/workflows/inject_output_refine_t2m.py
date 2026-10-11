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

EPS_FACTOR = 1.0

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

    model_input_hrrr = hrrr[
        "model_input"
    ]

    model_input_gfs = gfs[
        "model_input"
    ]

    predicted_channels = (

        len(hrrr["pl_vars"])
        *
        len(hrrr["levels"])

        +

        len(hrrr["sfc_vars"])
    )

    nlat = (
        model_input_hrrr.shape[1]
    )

    nlon = (
        model_input_hrrr.shape[2]
    )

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
        / "output_refine_t2m_response.png"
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
    print("OUTPUT_REFINE T2M INJECTION")
    print("=" * 80)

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

    # -------------------------------------------------
    # Extract tensors
    # -------------------------------------------------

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
        ],
    )

    (
        output_refine,
        diff_scaled,
        noised,
    ) = probe(
        X,
        training=False,
    )

    output_refine = (
        output_refine.numpy()
    )

    diff_scaled = (
        diff_scaled.numpy()
    )

    noised = (
        noised.numpy()
    )

    print()
    print(
        "output_refine:",
        output_refine.shape
    )

    # -------------------------------------------------
    # Baseline forecast_norm
    # -------------------------------------------------

    shortcut0 = (

        output_refine

        +

        diff_scaled

        +

        noised
    )

    forecast0 = shortcut0[
        :,
        3:-2,
        1:,
        :
    ]

    # -------------------------------------------------
    # Inject local perturbation
    # -------------------------------------------------

    output_refine_pert = (
        output_refine.copy()
    )

    eps = (
        output_refine.std()
        * EPS_FACTOR
    )

    H = output_refine.shape[1]
    W = output_refine.shape[2]

    cy = H // 2
    cx = W // 2

    output_refine_pert[
        0,
        cy-PATCH_RADIUS:cy+PATCH_RADIUS,
        cx-PATCH_RADIUS:cx+PATCH_RADIUS,
        CHANNEL,
    ] += eps

    print(
        "epsilon:",
        float(eps)
    )

    # -------------------------------------------------
    # Perturbed forecast_norm
    # -------------------------------------------------

    shortcut1 = (

        output_refine_pert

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


if __name__ == "__main__":
    main()
