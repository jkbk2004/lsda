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

SIGMA = 100.0


# =====================================================
# DIAGNOSTICS
# =====================================================

def print_diagnostics(
    mode,
    background_coeff,
    coeff,
    background_latent,
    perturbed_latent,
):

    latent_diff = (
        perturbed_latent
        - background_latent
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
        "delta coeff:",
        float(
            coeff[mode]
            - background_coeff[mode]
        )
    )

    print()

    print(
        "latent diff mean:",
        float(
            latent_diff.mean()
        )
    )

    print(
        "latent diff std:",
        float(
            latent_diff.std()
        )
    )

    print(
        "latent diff max abs:",
        float(
            np.abs(
                latent_diff
            ).max()
        )
    )


# =====================================================
# PLOT
# =====================================================

def save_plot(
    mode,
    background_latent,
    perturbed_latent,
):

    #
    # latent magnitude
    #

    background = np.linalg.norm(
        background_latent,
        axis=-1,
    )

    perturbed = np.linalg.norm(
        perturbed_latent,
        axis=-1,
    )

    diff = (
        perturbed
        - background
    )

    vmax = max(

        np.max(
            np.abs(background)
        ),

        np.max(
            np.abs(perturbed)
        ),
    )

    dvmax = np.max(
        np.abs(diff)
    )

    fig = plt.figure(
        figsize=(15, 5)
    )

    # -------------------------------------------------
    # Background
    # -------------------------------------------------

    ax1 = fig.add_subplot(
        131
    )

    im = ax1.imshow(
        background,
        origin="lower",
    )

    ax1.set_title(
        f"Latent Norm PC{mode+1}"
    )

    plt.colorbar(
        im,
        ax=ax1,
    )

    # -------------------------------------------------
    # Perturbed
    # -------------------------------------------------

    ax2 = fig.add_subplot(
        132
    )

    im = ax2.imshow(
        perturbed,
        origin="lower",
    )

    ax2.set_title(
        f"Perturbed Norm PC{mode+1}"
    )

    plt.colorbar(
        im,
        ax=ax2,
    )

    # -------------------------------------------------
    # Difference
    # -------------------------------------------------

    ax3 = fig.add_subplot(
        133
    )

    im = ax3.imshow(
        diff,
        origin="lower",
        cmap="RdBu_r",
        vmin=-dvmax,
        vmax=dvmax,
    )

    ax3.set_title(
        f"Δ Norm σ={SIGMA}"
    )

    plt.colorbar(
        im,
        ax=ax3,
    )

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        / f"latent_norm_pc{mode+1:02d}.png"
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
    print("FORECAST MAPPER DIAGNOSTIC")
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

    mapper.summary()

    # -------------------------------------------------
    # Background
    # -------------------------------------------------

    background_coeff = (
        mapper.background_coeff.copy()
    )

    background_latent = (
        mapper(
            background_coeff
        )
    )

    print()

    print(
        "latent shape:",
        background_latent.shape,
    )

    # -------------------------------------------------
    # Perturb PCA modes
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

        print_diagnostics(

            mode,

            background_coeff,

            coeff,

            background_latent,

            perturbed_latent,
        )

        save_plot(

            mode,

            background_latent,

            perturbed_latent,
        )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
