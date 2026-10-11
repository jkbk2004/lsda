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


# =====================================================
# OBS SET
# =====================================================

class T2MObservationSet:

    def __init__(
        self,
        observations,
    ):
        self.observations = observations

    def values(self):

        return np.array(
            [
                o.value
                for o in self.observations
            ],
            dtype=np.float64,
        )

    def errors(self):

        return np.array(
            [
                o.error
                for o in self.observations
            ],
            dtype=np.float64,
        )

    def summary(self):

        print()

        print(
            "=" * 60
        )

        print(
            "T2M OBSERVATIONS"
        )

        print(
            "=" * 60
        )

        for obs in self.observations:

            print(
                f"{obs.station:6s} "
                f"lat={obs.lat:8.3f} "
                f"lon={obs.lon:9.3f} "
                f"T={obs.value:6.2f}"
            )
