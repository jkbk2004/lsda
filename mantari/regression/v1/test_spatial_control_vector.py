#!/usr/bin/env python3

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

import numpy as np

from mantari.spatial_control_vector import (
    SpatialPCAControlVector,
)


def run():

    background = np.zeros(
        (
            1054,
            65,
        ),
        dtype=np.float32,
    )

    analysis = np.ones(
        (
            1054,
            65,
        ),
        dtype=np.float32,
    )

    control = SpatialPCAControlVector(
        background,
        analysis,
    )

    assert (
        control.npoints
        ==
        1054
    )

    assert (
        control.nmodes
        ==
        65
    )

    assert (
        control.size
        ==
        1054 * 65
    )

    vector = (
        control.flatten()
    )

    assert (
        vector.shape[0]
        ==
        1054 * 65
    )

    control.summary()

    print()
    print(
        "PASS spatial_control_vector"
    )


if __name__ == "__main__":
    run()
