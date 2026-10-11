#!/usr/bin/env python3

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

import numpy as np

from mantari.lbfgs_optimizer import (
    LBFGSOptimizer,
)


def run():

    def cost(x):

        return np.sum(
            x ** 2
        )

    optimizer = LBFGSOptimizer(
        max_iter=20,
    )

    x0 = np.array(
        [1.0, -2.0],
        dtype=np.float64,
    )

    x, J, G = optimizer.optimize(
        cost,
        x0,
    )

    assert (
        J[-1]
        < J[0]
    )

    print()

    print(
        "PASS lbfgs_optimizer"
    )


if __name__ == "__main__":
    run()
