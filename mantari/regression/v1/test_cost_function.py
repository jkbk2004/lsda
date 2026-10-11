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

from mantari.cost_function import (
    CostFunction,
)


# =====================================================
# TEST
# =====================================================

def run():

    #
    # Background coefficients
    #

    xb = np.zeros(
        3,
        dtype=np.float32,
    )

    #
    # Synthetic observations
    #

    obs = np.array(
        [
            1.0,
            2.0,
        ],
        dtype=np.float32,
    )

    #
    # Cost object
    #

    cost = CostFunction(

        background_coefficients=
            xb,

        observations=
            obs,

        observation_error=1.0,

        background_error=1.0,
    )

    #
    # Analysis coefficients
    #

    xa = np.array(
        [
            0.5,
            0.0,
            1.0,
        ],
        dtype=np.float32,
    )

    #
    # Model equivalents
    #

    Hx = np.array(
        [
            1.1,
            1.8,
        ],
        dtype=np.float32,
    )

    #
    # Individual terms
    #

    jb = cost.Jb(
        xa
    )

    jo = cost.Jo(
        Hx
    )

    total = cost.total(
        xa,
        Hx,
    )

    #
    # Checks
    #

    assert jb > 0.0

    assert jo > 0.0

    assert total > 0.0

    #
    # Diagnostics
    #

    diag = cost.diagnostics(
        Hx
    )

    assert "rmse" in diag

    assert "bias" in diag

    assert "Jo" in diag

    #
    # Summary
    #

    cost.summary(
        xa,
        Hx,
    )

    print()
    print(
        "PASS cost function"
    )


# =====================================================
# ENTRY
# =====================================================

if __name__ == "__main__":

    run()
