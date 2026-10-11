#!/usr/bin/env python3

from pathlib import Path
import sys

# =====================================================
# PYTHON PATH
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

# =====================================================
# IMPORTS
# =====================================================

import numpy as np

from mantari.pca import (
    LatentPCA,
)

from mantari.forecast_mapper import (
    LatentForecastMapper,
)


# =====================================================
# TEST
# =====================================================

def run():

    #
    # Load real latent assets
    #

    latent_background = np.load(
        "experiments/latent/latent_background.npy"
    )

    mean_state = np.load(
        "experiments/latent/latent_mean.npy"
    )

    basis = np.load(
        "experiments/latent/latent_pca_basis.npy"
    )

    # -------------------------------------------------
    # PCA
    # -------------------------------------------------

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
    # Background control vector
    # -------------------------------------------------

    coeff = (
        mapper.background_coeff.copy()
    )

    # -------------------------------------------------
    # Latent reconstruction
    # -------------------------------------------------

    latent = mapper.latent(
        coeff
    )

    assert (
        latent.shape
        ==
        latent_background.shape
    )

    # -------------------------------------------------
    # Forecast representation
    # -------------------------------------------------

    field = mapper(
        coeff
    )

    assert (
        field.shape
        ==
        (
            34,
            31,
            256,
        )
    )

    assert np.isfinite(
        field
    ).all()

    assert (
        field.std()
        > 0.0
    )

    # ------------------------------------------
