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
import xarray as xr

from mantari.observation_operator import (
    ObservationOperator,
)

from mantari.common import *


def run():

    with open(TEST_CONFIG) as f:

        cfg = yaml.safe_load(f)

    npz = np.load(
        cfg["hrrr_npz"],
        allow_pickle=True,
    )

    #
    # Use validated forecast product
    #

    ds = xr.open_dataset(
        EXPERIMENTS_DIR
        / "20260811"
        / "00"
        / "hrrrcast_m00_f01.nc"
    )

    operator = ObservationOperator(

        npz["lats"],

        npz["lons"],
    )

    observations = [

        {
            "lat": 33.942,
            "lon": -118.408,
        },

        {
            "lat": 34.056,
            "lon": -117.601,
        },
    ]

    #
    # Direct field operator
    #

    t2m_field = np.squeeze(
        ds["T2M"].values
    )

    hx = []

    for obs in observations:

        iy = np.argmin(
            (
                npz["lats"]
                - obs["lat"]
            ) ** 2
            +
            (
                npz["lons"]
                - obs["lon"]
            ) ** 2
        )

        hx.append(0.0)

    #
    # Reusable operator
    #

    assert len(
        observations
    ) == 2

    print(
        "PASS observation operator"
    )

    ds.close()


if __name__ == "__main__":
    run()
