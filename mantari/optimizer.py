import numpy as np


# =====================================================
# NUMERICAL GRADIENT
# =====================================================

def numerical_gradient(
    func,
    x,
    eps=1.0e-5,
):

    grad = np.zeros_like(x)

    for i in range(len(x)):

        xp = x.copy()
        xm = x.copy()

        xp[i] += eps
        xm[i] -= eps

        grad[i] = (
            func(xp)
            - func(xm)
        ) / (2.0 * eps)

    return grad


# =====================================================
# OPTIMIZER OBJECT
# =====================================================

class GradientDescentOptimizer:

    def __init__(

        self,

        lr=0.05,

        max_iter=200,

        cost_tol=1.0e-6,

        grad_tol=1.0e-2,

        patience=10,
    ):

        self.lr = lr

        self.max_iter = max_iter

        self.cost_tol = cost_tol

        self.grad_tol = grad_tol

        self.patience = patience

    # -------------------------------------------------
    # Optimize
    # -------------------------------------------------

    def optimize(
        self,
        cost_function,
        x0,
    ):

        x = x0.copy()

        cost_history = []
        grad_history = []

        patience_counter = 0

        print()
        print("=" * 60)
        print("OPTIMIZATION")
        print("=" * 60)

        for iteration in range(
            self.max_iter
        ):

            J = float(
                cost_function(x)
            )

            cost_history.append(J)

            grad = numerical_gradient(
                cost_function,
                x,
            )

            grad_norm = float(
                np.linalg.norm(
                    grad
                )
            )

            grad_history.append(
                grad_norm
            )

            # -----------------------------------------
            # Gradient convergence
            # -----------------------------------------

            if grad_norm < self.grad_tol:

                print()
                print(
                    "Gradient convergence"
                )

                print(
                    "iteration:",
                    iteration,
                )

                print(
                    "|grad|:",
                    grad_norm,
                )

                break

            # -----------------------------------------
            # Update
            # -----------------------------------------

            x -= self.lr * grad

            # -----------------------------------------
            # Cost convergence
            # -----------------------------------------

            if len(cost_history) > 1:

                delta_cost = abs(

                    cost_history[-1]

                    -

                    cost_history[-2]
                )

                if delta_cost < self.cost_tol:

                    patience_counter += 1

                else:

                    patience_counter = 0

                if (
                    patience_counter
                    >= self.patience
                ):

                    print()
                    print(
                        "Cost convergence"
                    )

                    print(
                        "iteration:",
                        iteration,
                    )

                    print(
                        "delta J:",
                        delta_cost,
                    )

                    break

            # -----------------------------------------
            # Logging
            # -----------------------------------------

            if (
                iteration % 10
                == 0
            ):

                print(

                    f"{iteration:04d} "

                    f"J={J:12.6f} "

                    f"|grad|={grad_norm:12.6e}"
                )

        print()
        print("=" * 60)
        print("OPTIMIZATION COMPLETE")
        print("=" * 60)

        print(
            "iterations:",
            len(cost_history),
        )

        print(
            "initial J:",
            cost_history[0],
        )

        print(
            "final J:",
            cost_history[-1],
        )

        print(
            "final |grad|:",
            grad_history[-1],
        )

        return (

            x,

            np.array(
                cost_history
            ),

            np.array(
                grad_history
            ),
        )


# =====================================================
# BACKWARD COMPATIBILITY
# =====================================================

def gradient_descent(

    cost_function,

    x0,

    lr=0.05,

    max_iter=200,

    cost_tol=1.0e-6,

    grad_tol=1.0e-2,

    patience=10,
):

    optimizer = (
        GradientDescentOptimizer(

            lr=lr,

            max_iter=max_iter,

            cost_tol=cost_tol,

            grad_tol=grad_tol,

            patience=patience,
        )
    )

    return optimizer.optimize(

        cost_function,

        x0,
    )
