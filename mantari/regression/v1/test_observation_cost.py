#!/usr/bin/env python3

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

import numpy as np

from mantari.observation_cost import (
    ObservationCost,
)


def run():

    obs = np.array(
        [10.0, 20.0, 30.0],
        dtype=np.float32,
    )

    hx = np.array(
        [11.0, 18.0, 31.0],
        dtype=np.float32,
    )

    cost = ObservationCost(
        obs,
        observation_error=1.0,
    )

    assert cost.cost(hx) > 0

    assert cost.rmse(hx) > 0

    cost.summary(hx)

    print()
    print(
        "PASS observation_cost"
    )


if __name__ == "__main__":
    run()
