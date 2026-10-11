import numpy as np

from mantari.observation_cost import (
    ObservationCost,
)


class CostFunction:

    def __init__(

        self,

        background_coefficients,

        observations,

        observation_error=1.0,

        background_error=1.0,
    ):

        self.background = np.asarray(
            background_coefficients,
            dtype=np.float32,
        )

        self.background_error = float(
            background_error
        )

        self.observation_cost = (
            ObservationCost(

                observations,

                observation_error=
                    observation_error,
            )
        )

    # =================================================
    # BACKGROUND COST
    # =================================================

    def Jb(
        self,
        coefficients,
    ):

        dx = (
            coefficients
            - self.background
        )

        return float(

            0.5

            *

            np.sum(
                dx ** 2
            )

            /

            self.background_error
        )

    # =================================================
    # OBSERVATION COST
    # =================================================

    def Jo(
        self,
        Hx,
    ):

        return (
            self.observation_cost.cost(
                Hx
            )
        )

    # =================================================
    # TOTAL COST
    # =================================================

    def total(

        self,

        coefficients,

        Hx,
    ):

        return (

            self.Jb(
                coefficients
            )

            +

            self.Jo(
                Hx
            )
        )

    # =================================================
    # DIAGNOSTICS
    # =================================================

    def diagnostics(
        self,
        Hx,
    ):

        return {

            "rmse":

                self.observation_cost.rmse(
                    Hx
                ),

            "bias":

                self.observation_cost.bias(
                    Hx
                ),

            "Jo":

                self.Jo(
                    Hx
                ),
        }

    # =================================================
    # SUMMARY
    # =================================================

    def summary(

        self,

        coefficients,

        Hx,
    ):

        print()
        print("=" * 80)
        print("COST FUNCTION")
        print("=" * 80)

        print(
            "Jb:",
            self.Jb(
                coefficients
            )
        )

        print(
            "Jo:",
            self.Jo(
                Hx
            )
        )

        print(
            "J:",
            self.total(
                coefficients,
                Hx,
            )
        )

        diag = self.diagnostics(
            Hx
        )

        print(
            "RMSE:",
            diag["rmse"]
        )

        print(
            "Bias:",
            diag["bias"]
        )
