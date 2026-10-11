import numpy as np

from scipy.optimize import minimize


class LBFGSOptimizer:
    """
    L-BFGS-B optimizer.

    Designed for large control vectors such as:

        SpatialPCAControlVector

            (1054, 65)

        size = 68,510

    Unlike numerical finite-difference gradient descent,
    L-BFGS can scale to much larger state vectors.

    Current version:

        No analytic gradient supplied.

    Future version:

        Supply analytic/autograd gradient.
    """

    def __init__(
        self,
        max_iter=100,
        tolerance=1.0e-6,
    ):

        self.max_iter = max_iter
        self.tolerance = tolerance

    # =================================================
    # OPTIMIZE
    # =================================================

    def optimize(
        self,
        cost_function,
        x0,
    ):

        cost_history = []

        print()
        print("=" * 60)
        print("L-BFGS OPTIMIZATION")
        print("=" * 60)

        def objective(x):

            J = float(
                cost_function(x)
            )

            cost_history.append(J)

            return J

        result = minimize(

            objective,

            x0,

            method="L-BFGS-B",

            options={

                "maxiter":
                    self.max_iter,

                "ftol":
                    self.tolerance,

                "disp":
                    True,
            },
        )

        print()
        print("=" * 60)
        print("L-BFGS COMPLETE")
        print("=" * 60)

        print(
            "success:",
            result.success,
        )

        print(
            "message:",
            result.message,
        )

        print(
            "iterations:",
            result.nit,
        )

        if len(cost_history) > 0:

            print(
                "initial J:",
                cost_history[0],
            )

            print(
                "final J:",
                cost_history[-1],
            )

        return (

            result.x,

            np.asarray(
                cost_history,
                dtype=np.float64,
            ),

            np.array([]),
        )

    # =================================================
    # SUMMARY
    # =================================================

    def summary(self):

        print()
        print("=" * 80)
        print("LBFGS OPTIMIZER")
        print("=" * 80)

        print(
            "max_iter:",
            self.max_iter,
        )

        print(
            "tolerance:",
            self.tolerance,
        )

    # =================================================
    # STRING
    # =================================================

    def __repr__(self):

        return (

            "LBFGSOptimizer("

            f"max_iter={self.max_iter}, "

            f"tolerance={self.tolerance}"

            ")"
        )
