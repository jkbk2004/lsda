#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

import yaml
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

import resnet

from mantari.decoder_runtime import DecoderRuntime
from mantari.tail_model_runtime import TailModelRuntime
from mantari.fcst_emulator import ForecastEmulator


# =====================================================
# SETTINGS
# =====================================================

CHANNEL = 115
EPS_FACTOR = 2.0
PATCH_RADIUS = 6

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


# =====================================================
# PLOT
# =====================================================

def plot_response(
    field0,
    field1,
    title,
    outfile,
):

    delta = field1 - field0

    vmax = np.max(
        np.abs(delta)
    )

    if vmax == 0:
        vmax = 1e-12

    fig = plt.figure(
        figsize=(15, 5)
    )

    ax1 = fig.add_subplot(131)

    im = ax1.imshow(
        field0,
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
        field1,
        origin="lower",
    )

    ax2.set_title(
        "Perturbed"
    )

    plt.colorbar(
        im,
        ax=ax2,
    )

    ax3 = fig.add_subplot(133)

    im = ax3.imshow(
        delta,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )

    ax3.set_title(
        "Response"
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


# =====================================================
# MAIN
# =====================================================

def main():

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

    probe = tf.keras.Model(
        inputs=model.input,
        outputs=[

            model.get_layer(
                "time_bn_relu_relu"
            ).output,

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
                "processor_13_res_14_relu"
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
        time_vec,
        processed,
        skip0,
        skip1,
        processor_output,
        diff_scaled,
        noised,
    ) = probe(
        X,
        training=False,
    )

    time_vec = time_vec.numpy()
    processed = processed.numpy()
    skip0 = skip0.numpy()
    skip1 = skip1.numpy()
    processor_output = processor_output.numpy()
    diff_scaled = diff_scaled.numpy()
    noised = noised.numpy()

    decoder = DecoderRuntime(
        model
    )

    tail = TailModelRuntime()

    #
    # BASELINE
    #

    baseline = decoder.decode_features(
        processor_output,
        skip1,
        skip0,
        processed,
        time_vec,
    )

    forecast0 = tail.forecast(
        baseline["refine"],
        diff_scaled,
        noised,
    )

    #
    # PERTURB
    #

    p2 = processor_output.copy()

    eps = (
        processor_output.std()
        * EPS_FACTOR
    )

    h = p2.shape[1]
    w = p2.shape[2]

    cy = h // 2
    cx = w // 2

    p2[
        0,
        cy-PATCH_RADIUS:cy+PATCH_RADIUS,
        cx-PATCH_RADIUS:cx+PATCH_RADIUS,
        CHANNEL,
    ] += eps

    print()
    print("channel :", CHANNEL)
    print("epsilon :", float(eps))

    #
    # PERTURBED
    #

    pert = decoder.decode_features(
        p2,
        skip1,
        skip0,
        processed,
        time_vec,
    )

    forecast1 = tail.forecast(
        pert["refine"],
        diff_scaled,
        noised,
    )

    #
    # EMULATOR
    #

    emulator = ForecastEmulator(
        cfg["hrrr_npz"]
    )

    ds0 = emulator.run(
        forecast0
    )

    ds1 = emulator.run(
        forecast1
    )

    #
    # T2M
    #

    t2m0 = np.squeeze(
        ds0["T2M"].values
    )

    t2m1 = np.squeeze(
        ds1["T2M"].values
    )

    dt2m = t2m1 - t2m0

    print()
    print("ΔT2M mean    :", float(dt2m.mean()))
    print("ΔT2M std     :", float(dt2m.std()))
    print("ΔT2M max abs :", float(
        np.max(np.abs(dt2m))
    ))

    plot_response(
        t2m0,
        t2m1,
        f"T2M Response Ch {CHANNEL}",
        FIGURE_DIR /
        f"t2m_response_ch{CHANNEL}.png",
    )

    #
    # REFC
    #

    if "REFC" in ds0:

        plot_response(
            np.squeeze(ds0["REFC"].values),
            np.squeeze(ds1["REFC"].values),
            f"REFC Response Ch {CHANNEL}",
            FIGURE_DIR /
            f"refc_response_ch{CHANNEL}.png",
        )

    #
    # CAPE
    #

    if "CAPE" in ds0:

        plot_response(
            np.squeeze(ds0["CAPE"].values),
            np.squeeze(ds1["CAPE"].values),
            f"CAPE Response Ch {CHANNEL}",
            FIGURE_DIR /
            f"cape_response_ch{CHANNEL}.png",
        )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
