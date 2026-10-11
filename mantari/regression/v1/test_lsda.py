#!/usr/bin/env python3

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

import numpy as np

from mantari.lsda import (
    LSDA,
)


# =====================================================
# DUMMY PCA
# =====================================================

class DummyPCA:

    def project(
        self,
        latent,
    ):

        #
        # 1054 latent grid points
        # 65 PCA modes
        #

        return np.zeros(
            (
                1054,
                65,
            ),
            dtype=np.float32,
        )

    def reconstruct(
        self,
        coeff_field,
        ny,
        nx,
        nch,
    ):

        return np.zeros(
            (
                1,
                ny,
                nx,
                nch,
            ),
            dtype=np.float32,
        )


# =====================================================
# DUMMY OPTIMIZER
# =====================================================

class DummyOptimizer:

    def optimize(
        self,
        cost_function,
        x0,
    ):

        cost_history = np.array(
            [10.0, 5.0, 1.0],
            dtype=np.float32,
        )

        grad_history = np.array(
            [1.0, 0.5, 0.1],
            dtype=np.float32,
        )

        analysis = (
            x0.copy()
            + 0.25
        )

        return (
            analysis,
            cost_history,
            grad_history,
        )


# =====================================================
# COST
# =====================================================

def dummy_cost(
    coeffs,
):

    return float(
        np.sum(
            coeffs ** 2
        )
    )


# =====================================================
# TEST
# =====================================================

def run():

    latent_background = np.zeros(

        (
            1,
            34,
            31,
            256,
        ),

        dtype=np.float32,
    )

    solver = LSDA(

        pca=
            DummyPCA(),

        latent_background=
            latent_background,

        optimizer=
            DummyOptimizer(),
    )

    analysis = solver.solve(
        dummy_cost
    )

    assert analysis is not None

    assert (
        analysis.latent_analysis.shape
        ==
        latent_background.shape
    )

    #
    # Spatial coefficient field
    #

    assert (
        analysis.coefficients.shape
        ==
        (
            1054,
            65,
        )
    )

    assert (
        len(
            analysis.cost_history
        )
        ==
        3
    )

    assert (
        len(
            analysis.grad_history
        )
        ==
        3
    )

    analysis.summary()

    print()
    print(
        "PASS lsda"
    )


if __name__ == "__main__":
    run()
