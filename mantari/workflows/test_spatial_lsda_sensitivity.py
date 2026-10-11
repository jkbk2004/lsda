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

from mantari.spatial_control_vector import (
    SpatialPCAControlVector,
)


# =====================================================
# SETTINGS
# =====================================================

MODE = 0

SIGMA = 100.0


# =====================================================
# PLOT
# =====================================================

def save_plot(
    background,
    perturbed,
):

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

    ax1 = fig.add_subplot(131)

    im = ax1.imshow(
        background,
        origin="lower",
    )

    ax1.set_title(
        "Background"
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
        "Perturbed"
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
        "Response"
    )

    plt.colorbar(
        im,
        ax=ax3,
    )

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        / "spatial_lsda_response.png"
    )

    plt.savefig(
        outfile,
        dpi=150,
    )

    plt.close()

    print(
        outfile
    )


# =====================================================
# MAIN
# =====================================================

def main():

    print()
    print("=" * 80)
    print("SPATIAL LSDA SENSITIVITY")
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

    coeff_field = (
        mapper.background_coeff_field.copy()
    )

    control = (

        SpatialPCAControlVector
        .from_background_coeff_field(
            coeff_field
        )
    )

    control.summary()

    # -------------------------------------------------
    # Baseline
    # -------------------------------------------------

    background = (
        mapper.from_spatial_coefficients(
            control.background
        )
    )

    background = np.linalg.norm(
        background,
        axis=-1,
    )

    # -------------------------------------------------
    # Perturb one PCA mode everywhere
    # -------------------------------------------------

    control.analysis[
        :,
        MODE
    ] += SIGMA

    perturbed = (
        mapper.from_spatial_coefficients(
            control.analysis
        )
    )

    perturbed = np.linalg.norm(
        perturbed,
        axis=-1,
    )

    diff = (
        perturbed
        - background
    )

    print()
    print(
        "mode:",
        MODE + 1,
    )

    print(
        "delta:",
        SIGMA,
    )

    print()

    print(
        "response mean:",
        float(
            diff.mean()
        )
    )

    print(
        "response std:",
        float(
            diff.std()
        )
    )

    print(
        "response max abs:",
        float(
            np.abs(diff).max()
        )
    )

    save_plot(

        background,

        perturbed,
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
