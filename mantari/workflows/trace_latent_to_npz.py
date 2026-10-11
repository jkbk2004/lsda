#!/usr/bin/env python3

from mantari.common import *

import yaml
import numpy as np


# =====================================================
# CONFIG
# =====================================================

def load_config():

    with open(
        TEST_CONFIG,
        "r",
    ) as f:

        return yaml.safe_load(f)


# =====================================================
# HELPERS
# =====================================================

def describe_array(
    name,
    arr,
):

    print()
    print(
        f"{name}"
    )

    print(
        "shape:",
        arr.shape,
    )

    print(
        "dtype:",
        arr.dtype,
    )

    print(
        "mean:",
        float(
            np.mean(arr)
        ),
    )

    print(
        "std:",
        float(
            np.std(arr)
        ),
    )

    print(
        "min:",
        float(
            np.min(arr)
        ),
    )

    print(
        "max:",
        float(
            np.max(arr)
        ),
    )


# =====================================================
# MAIN
# =====================================================

def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("TRACE LATENT TO NPZ")
    print("=" * 80)

    # -------------------------------------------------
    # NPZ
    # -------------------------------------------------

    npz = np.load(
        cfg["hrrr_npz"],
        allow_pickle=True,
    )

    print()
    print("=" * 80)
    print("NPZ CONTENTS")
    print("=" * 80)

    for key in npz.files:

        obj = npz[key]

        if hasattr(
            obj,
            "shape",
        ):

            print(
                key,
                obj.shape,
            )

        else:

            print(key)

    # -------------------------------------------------
    # Model Input
    # -------------------------------------------------

    model_input = npz[
        "model_input"
    ]

    print()
    print("=" * 80)
    print("MODEL INPUT")
    print("=" * 80)

    describe_array(
        "model_input",
        model_input,
    )

    predicted_channels = 138

    describe_array(
        "predicted channels",

        model_input[
            :,
            :,
            :,
            :predicted_channels,
        ],
    )

    describe_array(
        "static channels",

        model_input[
            :,
            :,
            :,
            predicted_channels:
        ],
    )

    # -------------------------------------------------
    # Latent
    # -------------------------------------------------

    latent = np.load(
        EXPERIMENTS_DIR
        / "latent"
        / "latent_background.npy"
    )

    print()
    print("=" * 80)
    print("LATENT")
    print("=" * 80)

    describe_array(
        "latent_background",
        latent,
    )

    # -------------------------------------------------
    # PCA Assets
    # -------------------------------------------------

    mean_state = np.load(
        EXPERIMENTS_DIR
        / "latent"
        / "latent_mean.npy"
    )

    basis = np.load(
        EXPERIMENTS_DIR
        / "latent"
        / "latent_pca_basis.npy"
    )

    print()
    print("=" * 80)
    print("PCA")
    print("=" * 80)

    describe_array(
        "latent_mean",
        mean_state,
    )

    describe_array(
        "latent_basis",
        basis,
    )

    # -------------------------------------------------
    # Spatial Sizes
    # -------------------------------------------------

    print()
    print("=" * 80)
    print("GEOMETRY")
    print("=" * 80)

    print(
        "model_input:",
        model_input.shape,
    )

    print(
        "latent:",
        latent.shape,
    )

    ny = latent.shape[1]
    nx = latent.shape[2]

    print()

    print(
        "latent grid:",
        f"{ny} x {nx}",
    )

    print(
        "latent points:",
        ny * nx,
    )

    print(
        "latent channels:",
        latent.shape[-1],
    )

    print()

    print(
        "input channels:",
        model_input.shape[-1],
    )

    # -------------------------------------------------
    # Mean latent per location
    # -------------------------------------------------

    latent_norm = np.linalg.norm(
        latent[0],
        axis=-1,
    )

    print()
    print("=" * 80)
    print("LATENT NORM")
    print("=" * 80)

    describe_array(
        "latent_norm",
        latent_norm,
    )

    print()
    print("=" * 80)
    print("NEXT QUESTION")
    print("=" * 80)

    print()

    print(
        "How does latent_background map"
    )

    print(
        "back into model_input?"
    )

    print()

    print(
        "That mapping is the missing link"
    )

    print(
        "for analysis_npz v3."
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
