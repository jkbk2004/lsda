from pathlib import Path
import json

from mantari.observations import (
    T2MObservation,
    T2MObservationSet,
)


class ObservationProvider:
    """
    Generic observation provider.

    Future sources:

        METAR
        MADIS
        JEDI
        CSV
        JSON
        NetCDF

    Current:

        Manual observations
        JSON observations
    """

    # =================================================
    # MANUAL
    # =================================================

    def from_manual(
        self,
        observations,
    ):
        """
        observations:

        [
            {
                "station": "LAX",
                "lat": 33.94,
                "lon": -118.40,
                "value": 298.0,
            },
        ]
        """

        obs = []

        for row in observations:

            obs.append(

                T2MObservation(

                    station=
                        row["station"],

                    lat=
                        row["lat"],

                    lon=
                        row["lon"],

                    value=
                        row["value"],
                )
            )

        return T2MObservationSet(
            obs
        )

    # =================================================
    # JSON
    # =================================================

    def from_json(
        self,
        filename,
    ):

        filename = Path(
            filename
        )

        with open(
            filename,
            "r",
        ) as f:

            data = json.load(f)

        return self.from_manual(
            data
        )

    # =================================================
    # VALUES ONLY
    # =================================================

    def values(
        self,
        observation_set,
    ):

        return [

            obs.value

            for obs in observation_set.observations
        ]

    # =================================================
    # SUMMARY
    # =================================================

    def summary(
        self,
        observation_set,
    ):

        print()
        print("=" * 80)
        print("OBSERVATIONS")
        print("=" * 80)

        print(
            "count:",
            len(
                observation_set.observations
            )
        )

        print()

        for obs in observation_set.observations:

            print(

                obs.station,

                obs.lat,

                obs.lon,

                obs.value,
            )
