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


# ==========================================================
# SETTINGS
# ==========================================================

CHANNEL = 73
EPS_FACTOR = 0.05


# ==========================================================
# CUSTOM OBJECTS
# ==========================================================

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


# ==========================================================
# CONFIG
# ==========================================================

def load_config():

    with open(TEST_CONFIG) as f:
        return yaml.safe_load(f)


# ==========================================================
# INPUT BUILDER
# ==========================================================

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


# ==========================================================
# PLOTTER
# ==========================================================

def plot_compare(
    baseline,
    test,
    title,
    outfile,
):

    diff = test - baseline

    vmax = max(
        1e-12,
        np.max(np.abs(diff))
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
        test,
        origin="lower",
    )

    ax2.set_title(
        "Test"
    )

    plt.colorbar(
        im,
        ax=ax2,
    )

    ax3 = fig.add_subplot(133)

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

    plt.suptitle(title)

    plt.tight_layout()

    plt.savefig(
        outfile,
        dpi=150,
    )

    plt.close()

    print(outfile)


# ==========================================================
# MAIN
# ==========================================================

def main():

    cfg = load_config()

    print("=" * 80)
    print("ENCODER/DECODER ROUNDTRIP TEST")
    print("=" * 80)

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )

    print()
    print("Layer list")
    print()

    for layer in model.layers:

        try:
            print(
                layer.name,
                layer.output.shape,
            )
        except Exception:
            print(
                layer.name
            )

    X = build_operational_input(
        cfg["hrrr_npz"],
        cfg["gfs_npz"],
    )

    #
    # TODO
    #
    # identify:
    #
    # p2 tensor
    # bottleneck tensor
    # decoder output tensor
    #
    # after layer dump above
    #

    probe = tf.keras.Model(
        inputs=model.input,
        outputs=[
            model.get_layer(
                "output_refine_recomp"
            ).output,
        ],
    )

    output_refine = probe(
        X,
        training=False,
    )[0].numpy()

    print()
    print(
        "output_refine:",
        output_refine.shape,
    )

    output_refine_pert = (
        output_refine.copy()
    )

    eps = (
        output_refine.std()
        * EPS_FACTOR
    )

    output_refine_pert[
        ...,
        CHANNEL,
    ] += eps

    print(
        "epsilon:",
        float(eps),
    )

    emulator = ForecastEmulator(
        cfg["hrrr_npz"]
    )

    #
    # Replace with
    # actual decoder-runtime
    # once bottleneck layer found.
    #

    forecast0 = output_refine

    forecast1 = output_refine_pert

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

    delta = t2m1 - t2m0

    print()
    print(
        "ΔT2M mean:",
        float(delta.mean())
    )

    print(
        "ΔT2M std:",
        float(delta.std())
    )

    print(
        "ΔT2M max abs:",
        float(
            np.abs(delta).max()
        )
    )

    plot_compare(
        t2m0,
        t2m1,
        "T2M Response",
        FIGURE_DIR
        / "t2m_response.png",
    )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
