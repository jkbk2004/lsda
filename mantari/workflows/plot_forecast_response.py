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

MODES = [0, 1, 2, 3, 4]

SIGMA = 100.0


# =====================================================
# PLOT
# =====================================================

def save_plot(
    mode,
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
    )

    ax1.set_title(
        f"Background PC{mode+1}"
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
        f"Perturbed PC{mode+1}"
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
        f"Δ Response σ={SIGMA}"
    )

    plt.colorbar(
        im,
        ax=ax3,
    )

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        / f"forecast_response_pc{mode+1:02d}.png"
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
    print("FORECAST RESPONSE")
    print("=" * 80)

    # -------------------------------------------------
    # State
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

    # -------------------------------------------------
    # Background latent representation
    # -------------------------------------------------

    background_latent = (
        mapper(
            background_coeff
        )
    )

    #
    # Latent norm
    #

    background_field = (
        np.linalg.norm(
            background_latent,
            axis=-1,
        )
    )

    print()

    print(
        "background field:"
    )

    print(
        background_field.shape
    )

    # -------------------------------------------------
    # Perturb modes
    # -------------------------------------------------

    for mode in MODES:

        coeff = (
            background_coeff.copy()
        )

        coeff[
            mode
        ] += SIGMA

        perturbed_latent = (
            mapper(
                coeff
            )
        )

        perturbed_field = (
            np.linalg.norm(
                perturbed_latent,
                axis=-1,
            )
        )

        diff = (
            perturbed_field
            - background_field
        )

        print()
        print("=" * 60)
        print(f"PC{mode+1}")
        print("=" * 60)

        print(
            "background coeff:",
            float(
                background_coeff[mode]
            )
        )

        print(
            "perturbed coeff:",
            float(
                coeff[mode]
            )
        )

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

            mode,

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
