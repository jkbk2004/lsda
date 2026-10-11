import numpy as np


class ObservationCost:
    """
    Observation-space cost evaluation.

    Computes:

        Jo = 0.5 * (Hx - y)^T R^-1 (Hx - y)

    where:

        y  = observations
        Hx = model equivalents
        R  = observation error variance
    """

    def __init__(

        self,

        observations,

        observation_error=1.0,
    ):

        self.observations = np.asarray(
            observations,
            dtype=np.float32,
        )

        self.observation_error = float(
            observation_error
        )

    # =================================================
    # INNOVATION
    # =================================================

    def innovation(
        self,
        Hx,
    ):

        Hx = np.asarray(
            Hx,
            dtype=np.float32,
        )

        return (
            Hx
            - self.observations
        )

    # =================================================
    # COST
    # =================================================

    def cost(
        self,
        Hx,
    ):

        innovation = self.innovation(
            Hx
        )

        return float(

            0.5

            *

            np.sum(
                innovation ** 2
            )

            /

            self.observation_error
        )

    # =================================================
    # RMSE
    # =================================================

    def rmse(
        self,
        Hx,
    ):

        innovation = self.innovation(
            Hx
        )

        return float(

            np.sqrt(

                np.mean(
                    innovation ** 2
                )
            )
        )

    # =================================================
    # BIAS
    # =================================================

    def bias(
        self,
        Hx,
    ):

        innovation = self.innovation(
            Hx
        )

        return float(
            innovation.mean()
        )

    # =================================================
    # SUMMARY
    # =================================================

    def summary(
        self,
        Hx,
    ):

        print()
        print("=" * 80)
        print("OBSERVATION COST")
        print("=" * 80)

        print(
            "n_obs:",
            len(self.observations)
        )

        print(
            "cost:",
            self.cost(Hx)
        )

        print(
            "rmse:",
            self.rmse(Hx)
        )

        print(
            "bias:",
            self.bias(Hx)
        )
