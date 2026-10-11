#!/usr/bin/env python3

from mantari.common import *

import yaml
import numpy as np

from mantari.state import (
    State,
)

from mantari.pca import (
    LatentPCA,
)

from mantari.lbfgs_optimizer import (
    LBFGSOptimizer,
)

from mantari.lsda import (
    LSDA,
)

from mantari.analysis_store import (
    AnalysisStore,
)

from mantari.cost_function import (
    CostFunction,
)

from mantari.observation_provider import (
    ObservationProvider,
)

from mantari.observation_operator import (
    ObservationOperator,
)

from mantari.forecast_mapper import (
    LatentForecastMapper,
)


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
# OBSERVATIONS
# =====================================================

def build_socal_t2m_obs():

    provider = ObservationProvider()

    return provider.from_manual(

        [

            {
                "station": "LAX",
                "lat": 33.942,
                "lon": -118.408,
                "value": 298.0,
            },

            {
                "station": "ONT",
                "lat": 34.056,
                "lon": -117.601,
                "value": 303.0,
            },

            {
                "station": "SAN",
                "lat": 32.734,
                "lon": -117.190,
                "value": 296.0,
            },
        ]
    )


# =====================================================
# MAIN
# =====================================================

def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("REAL LSDA")
    print("=" * 80)

    # -------------------------------------------------
    # Background state
    # -------------------------------------------------

    state = (
        State.load_background()
    )

    latent_background = (
        state.latent
    )

    state.summary()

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

        nmodes=
            cfg["latent_modes"],
    )

    projected = (
        pca.project(
            latent_background
        )
    )

    print()
    print(
        "background coeff field:",
        projected.shape,
    )

    # -------------------------------------------------
    # Observations
    # -------------------------------------------------

    observation_set = (
        build_socal_t2m_obs()
    )

    observations = np.asarray(

        [

            obs.value

            for obs
            in observation_set.observations

        ],

        dtype=np.float32,
    )

    print()

    print(
        "observations:",
        observations,
    )

    # -------------------------------------------------
    # Grid
    # -------------------------------------------------

    npz = np.load(
        cfg["hrrr_npz"],
        allow_pickle=True,
    )

    lats = npz["lats"]
    lons = npz["lons"]

    # -------------------------------------------------
    # Observation operator
    # -------------------------------------------------

    operator = ObservationOperator(
        lats,
        lons,
    )

    mapper = LatentForecastMapper(

        pca=
            pca,

        latent_background=
            latent_background,

        latent_modes=
            cfg["latent_modes"],
    )

    operator.set_forecast_mapper(
        mapper
    )

    # -------------------------------------------------
    # Cost
    # -------------------------------------------------

    #
    # IMPORTANT:
    #
    # Spatial coefficients
    #
    # shape:
    #     (1054,65)
    #

    background_coeff_field = (
        projected
    )

    #
    # Flatten for optimizer
    #

    background_vector = (
        background_coeff_field.ravel()
    )

    cost = CostFunction(

        background_coefficients=
            background_vector,

        observations=
            observations,

        observation_error=
            cfg["observation_weight"],

        background_error=
            cfg["background_weight"],
    )

    # -------------------------------------------------
    # Objective
    # -------------------------------------------------

    def objective(x):

        coeff_field = x.reshape(
            background_coeff_field.shape
        )

        #
        # temporary global proxy
        #
        # use mean spatial coeffs
        #

        coeff_mean = np.mean(
            coeff_field,
            axis=0,
        )

        Hx = operator.H_coefficients(

            coeff_mean,

            observation_set.observations,

            variable="T2M",
        )

        return cost.total(
            x,
            Hx,
        )

    # -------------------------------------------------
    # Optimizer
    # -------------------------------------------------

    optimizer = LBFGSOptimizer(

        max_iter=
            cfg["optimizer"][
                "max_iterations"
            ]
    )

    # -------------------------------------------------
    # LSDA
    # -------------------------------------------------

    solver = LSDA(

        pca=
            pca,

        latent_background=
            latent_background,

        optimizer=
            optimizer,
    )

    analysis = (
        solver.solve(
            objective
        )
    )

    # -------------------------------------------------
    # Diagnostics
    # -------------------------------------------------

    analysis.summary()

    analysis.save()

    # -------------------------------------------------
    # Store
    # -------------------------------------------------

    analysis_dir = (
        EXPERIMENTS_DIR
        / "analysis"
    )

    store = AnalysisStore(
        analysis_dir
    )

    store.save_analysis(

        analysis,

        case_name=
            cfg["case_name"],

        source_npz=
            cfg["hrrr_npz"],
    )

    print()

    print(
        "Analysis stored:"
    )

    print(
        analysis_dir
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
