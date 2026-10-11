#!/usr/bin/env python3

from mantari.common import *

import numpy as np
import matplotlib.pyplot as plt

from mantari.fcst_emulator import (
    ForecastEmulator,
)


# =====================================================
# SETTINGS
# =====================================================

CHANNEL = 123

EPS = 1.0

PATCH_RADIUS = 4


# =====================================================
# PLOT
# =====================================================

def save_t2m_plot(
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
        "Baseline T2M"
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
        "Perturbed T2M"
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
        "ΔT2M"
    )

    plt.colorbar(
        im,
        ax=ax3,
    )

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        / "inject_t2m_channel_response.png"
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
    print("INJECT T2M CHANNEL")
    print("=" * 80)

    forecast_file = (
        EXPERIMENTS_DIR
        / "archive"
        / "unpadded_output.npy"
    )

    forecast = np.load(
        forecast_file
    )

    print()
    print(
        "forecast shape:",
        forecast.shape,
    )

    emulator = ForecastEmulator(
        TEST_CONFIG.replace(
            "config/test.yaml",
            ""
        )
        if False else
        load_config()["hrrr_npz"]
    )

    #
    # Baseline
    #

    ds0 = emulator.run(
        forecast
    )

    t2m0 = np.squeeze(
        ds0["T2M"].values
    )

    #
    # Local perturbation
    #

    pert = forecast.copy()

    H = forecast.shape[1]
    W = forecast.shape[2]

    cy = H // 2
    cx = W // 2

    pert[
        0,
        cy-PATCH_RADIUS:cy+PATCH_RADIUS,
        cx-PATCH_RADIUS:cx+PATCH_RADIUS,
        CHANNEL
    ] += EPS

    #
    # Perturbed
    #

    ds1 = emulator.run(
        pert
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
        "channel:",
        CHANNEL
    )

    print(
        "eps:",
        EPS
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
# CONFIG
# =====================================================

def load_config():

    import yaml

    with open(TEST_CONFIG) as f:
        return yaml.safe_load(f)


# =====================================================
# ENTRY
# =====================================================

if __name__ == "__main__":
    main()
