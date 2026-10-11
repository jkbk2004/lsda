#!/usr/bin/env python3

from mantari.common import *

import numpy as np
import matplotlib.pyplot as plt

from mantari.state import (
    State,
)

from mantari.pca import (
    LatentPCA,
)

from mantari.forecast_mapper import (
    LatentForecastMapper,
)


# =====================================================
# SETTINGS
# =====================================================

MODES = [0, 1, 2]

CHANNELS = [
    0,
    32,
    64,
    128,
    255,
]

SIGMA = 100.0


# =====================================================
# PLOT
# =====================================================

def save_plot(
    mode,
    channel,
    background,
    perturbed,
):

    diff = perturbed - background

    vmax = max(
        np.max(np.abs(background)),
        np.max(np.abs(perturbed)),
    )

    dvmax = np.max(
        np.abs(diff)
    )

    fig = plt.figure(
        figsize=(15, 5)
    )

    ax1 = fig.add_subplot(131)

    im = ax1.imshow(
        background,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )

    ax1.set_title(
        f"Background C{channel}"
    )

    plt.colorbar(
        im,
        ax=ax1,
    )

    ax2 = fig.add_subplot(132)

    im = ax2.imshow(
        perturbed,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )

    ax2.set_title(
        f"Perturbed C{channel}"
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
        vmin=-dvmax,
        vmax=dvmax,
    )

    ax3.set_title(
        f"Δ PC{mode+1}"
    )

    plt.colorbar(
        im,
        ax=ax3,
    )

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        / f"channel_response_pc{mode+1:02d}_c{channel:03d}.png"
    )

    plt.savefig(
        outfile,
        dpi=150,
    )

    plt.close()

    print(outfile)


# =====================================================
# DIAGNOSTICS
# =====================================================

def print_stats(
    mode,
    channel,
    diff,
):

    print()

    print(
        f"PC{mode+1} "
        f"Channel {channel}"
    )

    print(
        "mean:",
        float(diff.mean())
    )

    print(
        "std:",
        float(diff.std())
    )

    print(
        "max abs:",
        float(
            np.abs(diff).max()
        )
    )


# =====================================================
# MAIN
# =====================================================

def main():

    print()
    print("=" * 80)
    print("CHANNEL RESPONSE")
    print("=" * 80)

    # -------------------------------------------------
    # Background
    # -------------------------------------------------

    state = (
        State.load_background()
    )

    latent_background = (
        state.latent
    )

    # -------------------------------------------------
    # PCA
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

    pca = LatentPCA(

        mean_state=
            mean_state,

        basis=
            basis,

        nmodes=65,
    )

    # -------------------------------------------------
    # Mapper
    # -------------------------------------------------

    mapper = LatentForecastMapper(

        pca=
            pca,

        latent_background=
            latent_background,

        latent_modes=65,
    )

    background_coeff = (
        mapper.background_coeff.copy()
    )

    background = mapper(
        background_coeff
    )

    print()

    print(
        "latent representation:",
        background.shape,
    )

    # -------------------------------------------------
    # Perturb
    # -------------------------------------------------

    for mode in MODES:

        coeff = (
            background_coeff.copy()
        )

        coeff[
            mode
        ] += SIGMA

        perturbed = mapper(
            coeff
        )

        for channel in CHANNELS:

            background_field = (
                background[
                    :,
                    :,
                    channel
                ]
            )

            perturbed_field = (
                perturbed[
                    :,
                    :,
                    channel
                ]
            )

            diff = (
                perturbed_field
                - background_field
            )

            print_stats(

                mode,

                channel,

                diff,
            )

            save_plot(

                mode,

                channel,

                background_field,

                perturbed_field,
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
