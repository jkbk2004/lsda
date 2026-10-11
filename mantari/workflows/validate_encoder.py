#!/usr/bin/env python3

from mantari.common import *

import yaml
import numpy as np

from mantari.encoder_runtime import (
    EncoderRuntime,
)


def load_config():

    with open(
        TEST_CONFIG,
        "r",
    ) as f:

        return yaml.safe_load(f)


def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("VALIDATE ENCODER")
    print("=" * 80)

    # -------------------------------------------------
    # NPZ
    # -------------------------------------------------

    npz = np.load(
        cfg["hrrr_npz"],
        allow_pickle=True,
    )

    model_input = (
        npz["model_input"]
    )

    print()
    print(
        "model_input:",
        model_input.shape,
    )

    # -------------------------------------------------
    # Reference latent
    # -------------------------------------------------

    latent_reference = np.load(
        EXPERIMENTS_DIR
        / "latent"
        / "latent_background.npy"
    )

    print(
        "latent_reference:",
        latent_reference.shape,
    )

    # -------------------------------------------------
    # Runtime encoder
    # -------------------------------------------------

    encoder = EncoderRuntime(
        latent_reference=
            latent_reference
    )

    latent = encoder.encode(
        model_input
    )

    encoder.summary(
        latent
    )

    # -------------------------------------------------
    # Compare
    # -------------------------------------------------

    metrics = encoder.compare(

        latent_reference,

        latent,
    )

    print()
    print("=" * 80)
    print("COMPARISON")
    print("=" * 80)

    print(
        "RMSE:",
        metrics["rmse"]
    )

    print(
        "MAE:",
        metrics["mae"]
    )

    print(
        "CORR:",
        metrics["corr"]
    )

    # -------------------------------------------------
    # Validation
    # -------------------------------------------------

    assert metrics["corr"] > 0.999

    print()
    print("PASS encoder validation")

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
