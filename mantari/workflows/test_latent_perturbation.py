#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

import yaml
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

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


CHANNEL = 73
EPS_FACTOR = 0.05
PATCH_RADIUS = 2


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
            model_input_hrrr[:, :, :, :predicted_channels],
            model_input_gfs[0:1, :, :, :],
            rand_channel,
            model_input_hrrr[:, :, :, predicted_channels:],
            date_channel,
            step_channel,
            lead_channel,
        ],
        axis=-1,
    )

    return X.astype(np.float32)


def plot_channel_slice(field, title, outfile):

    plt.figure(figsize=(8, 6))

    plt.imshow(
        field,
        origin="lower",
    )

    plt.colorbar()

    plt.title(title)

    plt.tight_layout()

    plt.savefig(
        outfile,
        dpi=150,
    )

    plt.close()

    print(outfile)


def main():

    cfg = load_config()

    print("=" * 80)
    print("LATENT PERTURBATION TEST")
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
                "encoder_2_maxpooling"
            ).output,
            model.get_layer(
                "unpadded_output"
            ).output,
        ],
    )

    latent, forecast = probe(
        X,
        training=False,
    )

    latent = latent.numpy()
    forecast = forecast.numpy()

    print()
    print("latent shape   :", latent.shape)
    print("forecast shape :", forecast.shape)

    print()
    print("latent mean    :", float(latent.mean()))
    print("latent std     :", float(latent.std()))
    print("latent min     :", float(latent.min()))
    print("latent max     :", float(latent.max()))

    #
    # rank channels by RMS energy
    #

    channel_energy = np.sqrt(
        np.mean(
            latent[0] ** 2,
            axis=(0, 1),
        )
    )

    ranking = np.argsort(
        channel_energy
    )[::-1]

    print()
    print("=" * 80)
    print("TOP LATENT CHANNELS")
    print("=" * 80)

    for rank in range(20):

        ch = ranking[rank]

        print(
            f"{rank+1:2d} "
            f"channel={ch:3d} "
            f"rms={channel_energy[ch]:.6f}"
        )

    latent2 = latent.copy()

    eps = latent.std() * EPS_FACTOR

    h = latent.shape[1]
    w = latent.shape[2]

    cy = h // 2
    cx = w // 2

    latent2[
        0,
        cy-PATCH_RADIUS:cy+PATCH_RADIUS,
        cx-PATCH_RADIUS:cx+PATCH_RADIUS,
        CHANNEL,
    ] += eps

    delta = latent2 - latent

    print()
    print("channel        :", CHANNEL)
    print("epsilon        :", float(eps))
    print("delta rms      :", float(
        np.sqrt(np.mean(delta ** 2))
    ))

    plot_channel_slice(
        latent[0, :, :, CHANNEL],
        f"Latent Channel {CHANNEL}",
        FIGURE_DIR /
        f"latent_channel_{CHANNEL}.png",
    )

    plot_channel_slice(
        delta[0, :, :, CHANNEL],
        f"Perturbation Channel {CHANNEL}",
        FIGURE_DIR /
        f"latent_delta_{CHANNEL}.png",
    )

    np.save(
        FIGURE_DIR /
        "latent.npy",
        latent,
    )

    np.save(
        FIGURE_DIR /
        "latent_perturbed.npy",
        latent2,
    )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
