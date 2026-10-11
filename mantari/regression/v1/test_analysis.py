#!/usr/bin/env python3

from pathlib import Path
import sys

# -----------------------------------------------------
# Ensure repository root is on PYTHONPATH
# -----------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

import numpy as np

from mantari.analysis import (
    Analysis,
)


# =====================================================
# TEST
# =====================================================

def run():

    #
    # Synthetic latent state
    #

    latent_background = np.zeros(
        (
            1,
            34,
            31,
            256,
        ),
        dtype=np.float32,
    )

    latent_analysis = np.ones(
        (
            1,
            34,
            31,
            256,
        ),
        dtype=np.float32,
    )

    coefficients = np.zeros(
        (
            65,
        ),
        dtype=np.float32,
    )

    cost_history = np.array(
        [
            100.0,
            50.0,
            10.0,
        ],
        dtype=np.float32,
    )

    grad_history = np.array(
        [
            10.0,
            5.0,
            1.0,
        ],
        dtype=np.float32,
    )

    analysis = Analysis(

        latent_background=
            latent_background,

        latent_analysis=
            latent_analysis,

        coefficients=
            coefficients,

        cost_history=
            cost_history,

        grad_history=
            grad_history,
    )

    #
    # Shape checks
    #

    assert (
        analysis.latent_background.shape
        ==
        (
            1,
            34,
            31,
            256,
        )
    )

    assert (
        analysis.latent_analysis.shape
        ==
        (
            1,
            34,
            31,
            256,
        )
    )

    assert (
        analysis.coefficients.shape
        ==
        (
            65,
        )
    )

    #
    # Basic value checks
    #

    assert np.all(
        analysis.latent_background
        == 0.0
    )

    assert np.all(
        analysis.latent_analysis
        == 1.0
    )

    #
    # Summary should run
    #

    analysis.summary()

    print()
    print(
        "PASS analysis"
    )


# =====================================================
# ENTRY
# =====================================================

if __name__ == "__main__":
    run()
