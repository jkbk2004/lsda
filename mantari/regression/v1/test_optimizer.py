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

from mantari.optimizer import (
    GradientDescentOptimizer,
)


# =====================================================
# TEST
# =====================================================

def run():

    def cost(x):

        return np.sum(
            x ** 2
        )

    optimizer = (
        GradientDescentOptimizer(
            max_iter=50
        )
    )

    x0 = np.array(
        [1.0, -2.0],
        dtype=np.float32,
    )

    x, J, G = optimizer.optimize(
        cost,
        x0,
    )

    assert J[-1] < J[0]

    assert G[-1] < G[0]

    print(
        "PASS optimizer"
    )


# =====================================================
# ENTRY
# =====================================================

if __name__ == "__main__":

    run()
