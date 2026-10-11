#!/usr/bin/env python3

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

import numpy as np

from mantari.control_vector import (
    PCAControlVector,
)


def run():

    background = np.zeros(
        (65,),
        dtype=np.float32,
    )

    analysis = np.ones(
        (65,),
        dtype=np.float32,
    )

    control = PCAControlVector(

        background,

        analysis,
    )

    assert (
        control.shape
        ==
        (65,)
    )

    assert (
        control.size()
        ==
        65
    )

    assert (
        control.norm()
        > 0
    )

    assert (
        control.max_abs()
        == 1.0
    )

    control.summary()

    print()
    print(
        "PASS control vector"
    )


if __name__ == "__main__":
    run()
