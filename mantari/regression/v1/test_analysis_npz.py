#!/usr/bin/env python3

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

import yaml
import numpy as np

from mantari.analysis_npz import (
    create_analysis_npz,
)

from mantari.common import *


def run():

    with open(TEST_CONFIG) as f:

        cfg = yaml.safe_load(f)

    latent = np.zeros(
        (
            1,
            34,
            31,
            256,
        ),
        dtype=np.float32,
    )

    coeffs = np.zeros(
        (
            65,
        ),
        dtype=np.float32,
    )

    outfile = (
        EXPERIMENTS_DIR
        / "analysis_test.npz"
    )

    create_analysis_npz(

        cfg["hrrr_npz"],

        outfile,

        latent,

        coeffs,
    )

    data = np.load(
        outfile,
        allow_pickle=True,
    )

    assert (
        "latent_analysis"
        in data.files
    )

    assert (
        "analysis_coefficients"
        in data.files
    )

    print(
        "PASS analysis_npz"
    )


if __name__ == "__main__":
    run()
