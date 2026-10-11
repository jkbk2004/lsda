#!/usr/bin/env python3

from mantari.common import *

from mantari.observations import (
    T2MObservation,
    T2MObservationSet,
)

from mantari.t2m_operator import (
    T2MObservationOperator,
)

import yaml
import numpy as np


# =====================================================
# CONFIG
# =====================================================

def load_config():

    with open(TEST_CONFIG, "r") as f:
        return yaml.safe_load(f)


# =====================================================
# MAIN
# =====================================================

def main():

    ensure_dirs()

    cfg = load_config()

    # -------------------------------------------------
    # Load HRRR grid
    # -------------------------------------------------

    hrrr = np.load(
        cfg["hrrr_npz"],
        allow_pickle=True,
    )

    lats = hrrr["lats"]
    lons = hrrr["lons"]

    # -------------------------------------------------
    # Forecast
    # -------------------------------------------------

    forecast = np.load(
        FORECAST_REFERENCE
    )

    print()
    print("=" * 60)
    print("FORECAST")
    print("=" * 60)

    print(
        "shape:",
        forecast.shape,
    )

    # -------------------------------------------------
    # Stations
    # -------------------------------------------------

    stations = T2MObservationSet(

        [

            T2MObservation(
                station="LAX",
                lat=33.942,
                lon=-118.408,
                value=298.0,
                error=1.0,
            ),

            T2MObservation(
                station="ONT",
                lat=34.056,
                lon=-117.601,
                value=303.0,
                error=1.0,
            ),

            T2MObservation(
                station="SAN",
                lat=32.734,
                lon=-117.190,
                value=296.0,
                error=1.0,
            ),

        ]

    )

    stations.summary()

    # -------------------------------------------------
    # Observation operator
    # -------------------------------------------------

    operator = T2MObservationOperator(
        lats,
        lons,
    )

    operator.print_station_mapping(
        stations.observations
    )

    # -------------------------------------------------
    # Model T2M
    # -------------------------------------------------

    model_values = operator.H(
        forecast,
        stations.observations,
        physical=True,
    )

    obs_values = stations.values()

    innovations = (
        obs_values
        - model_values
    )

    # -------------------------------------------------
    # Report
    # -------------------------------------------------

    print()
    print("=" * 80)
    print("T2M COMPARISON")
    print("=" * 80)

    for i, station in enumerate(
        stations.observations
    ):

        print(
            f"{station.station:6s}  "
            f"OBS={obs_values[i]:8.2f} K  "
            f"MODEL={model_values[i]:8.2f} K  "
            f"OMB={innovations[i]:8.2f} K"
        )

    rmse = np.sqrt(
        np.mean(
            innovations ** 2
        )
    )

    bias = np.mean(
        innovations
    )

    print()
    print("=" * 80)
    print("STATISTICS")
    print("=" * 80)

    print(
        "Mean Innovation:",
        float(bias)
    )

    print(
        "RMSE:",
        float(rmse)
    )

    print()
    print("DONE")


# ======================================
# ENTRY
# =====================================================

if __name__ == "__main__":
    main()
