#!/usr/bin/env python3

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

from mantari.observation_provider import (
    ObservationProvider,
)


def run():

    provider = ObservationProvider()

    obs = provider.from_manual(

        [

            {
                "station": "LAX",
                "lat": 33.94,
                "lon": -118.40,
                "value": 298.0,
            },

            {
                "station": "ONT",
                "lat": 34.05,
                "lon": -117.60,
                "value": 303.0,
            },
        ]
    )

    assert (
        len(
            obs.observations
        )
        ==
        2
    )

    values = (
        provider.values(
            obs
        )
    )

    assert values == [
        298.0,
        303.0,
    ]

    provider.summary(
        obs
    )

    print()
    print(
        "PASS observation_provider"
    )


if __name__ == "__main__":
    run()
