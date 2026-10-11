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

from mantari.lbfgs_optimizer import (
    LBFGSOptimizer,
)


class DummyPCA:

    def project(
        self,
        latent,
    ):

        return np.zeros(
            (1054, 65),
            dtype=np.float32,
        )

    def reconstruct(
        self,
        coeffs,
        ny,
        nx,
        nch,
    ):

        return np.zeros(
            (1, ny, nx, nch),
            dtype=np.float32,
        )


def dummy_cost(
    coeffs,
):

    return np.sum(
        coeffs ** 2
    )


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
            LBFGSOptimizer(
                max_iter=5
            ),
    )

    analysis = solver.solve(
        dummy_cost
    )

    assert (
        analysis.latent_analysis.shape
        ==
        latent_background.shape
    )

    print(
        "PASS lbfgs_lsda"
    )


if __name__ == "__main__":
    run()
