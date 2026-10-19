from dataclasses import dataclass

import numpy as np


# =====================================================
# OBSERVATION
# =====================================================

@dataclass
class T2MObservation:

    station: str

    lat: float

    lon: float

    value: float

    error: float = 1.0

    source: str = "unknown"


# =====================================================
# OBS SET
# =====================================================

class T2MObservationSet:

    def __init__(
        self,
        observations,
    ):

        self.observations = observations

    # =================================================
    # VALUES
    # =================================================

    def values(self):

        return np.array(

            [
                obs.value
                for obs in self.observations
            ],

            dtype=np.float32,
        )

    # =================================================
    # ERRORS
    # =================================================

    def errors(self):

        return np.array(

            [
                obs.error
                for obs in self.observations
            ],

            dtype=np.float32,
        )

    # =================================================
    # LATITUDES
    # =================================================

    def latitudes(self):

        return np.array(

            [
                obs.lat
                for obs in self.observations
            ],

            dtype=np.float32,
        )

    # =================================================
    # LONGITUDES
    # =================================================

    def longitudes(self):

        return np.array(

            [
                obs.lon
                for obs in self.observations
            ],

            dtype=np.float32,
        )

    # =================================================
    # STATIONS
    # =================================================

    def stations(self):

        return [

            obs.station

            for obs in self.observations

        ]

    # =================================================
    # COUNT
    # =================================================

    def count(self):

        return len(
            self.observations
        )

    # =================================================
    # SOURCE COUNTS
    # =================================================

    def source_counts(self):

        counts = {}

        for obs in self.observations:

            counts[
                obs.source
            ] = (

                counts.get(
                    obs.source,
                    0,
                )

                + 1
            )

        return counts

    # =================================================
    # SUMMARY
    # =================================================

    def summary(self):

        print()

        print(
            "=" * 80
        )

        print(
            "T2M OBSERVATIONS"
        )

        print(
            "=" * 80
        )

        print()

        print(
            "count:",
            self.count()
        )

        print()

        for source, count in (
            self.source_counts().items()
        ):

            print(
                f"{source:12s} "
                f"{count:6d}"
            )

        print()

    # =================================================
    # DETAILED SUMMARY
    # =================================================

    def detailed_summary(self):

        print()

        print(
            "=" * 80
        )

        print(
            "T2M OBSERVATIONS"
        )

        print(
            "=" * 80
        )

        print()

        for obs in self.observations:

            print(

                f"{obs.station:12s} "

                f"{obs.source:10s} "

                f"lat={obs.lat:8.3f} "

                f"lon={obs.lon:9.3f} "

                f"T={obs.value:7.2f} "

                f"err={obs.error:5.2f}"

            )
