from scipy.optimize import minimize

import tensorflow as tf
import numpy as np


class LS3DVARSolver:

    def __init__(
        self,
        runtime,
    ):
        self.runtime = runtime

    def solve_t2m_d2m(
        self,
        latent_background,
        state,

        t2m_obs_y,
        t2m_obs_x,
        t2m_y_obs,
        t2m_sigma_obs,

        d2m_obs_y,
        d2m_obs_x,
        d2m_y_obs,
        d2m_sigma_obs,

        sigma_b,

        t2m_operator,
        d2m_operator,

        objective_function,

        max_iters,
    ):

        shape = latent_background.shape

        x0 = (
            latent_background
            .numpy()
            .reshape(-1)
        )

        history = []

        iteration = [0]

        def objective(x):

            latent = tf.reshape(
                tf.convert_to_tensor(
                    x,
                    dtype=tf.float32,
                ),
                shape,
            )

            with tf.GradientTape() as tape:

                tape.watch(
                    latent
                )

                (
                    J,
                    Jb,
                    Jobs,
                    innovation,
                    _,
                ) = objective_function(
                    latent,
                    latent_background,
                    self.runtime,
                    state,

                    t2m_obs_y,
                    t2m_obs_x,
                    t2m_y_obs,
                    t2m_sigma_obs,

                    d2m_obs_y,
                    d2m_obs_x,
                    d2m_y_obs,
                    d2m_sigma_obs,

                    sigma_b,

                    t2m_operator,
                    d2m_operator,
                )

            grad = tape.gradient(
                J,
                latent,
            )

            grad = tf.reshape(
                grad,
                [-1],
            ).numpy()

            innov_rms = float(
                tf.sqrt(
                    tf.reduce_mean(
                        innovation ** 2
                    )
                )
            )

            grad_norm = float(
                np.linalg.norm(
                    grad
                )
            )

            iteration[0] += 1

            history.append(
                {
                    "iter": iteration[0],
                    "J": float(J),
                    "Jb": float(Jb),
                    "Jobs": float(Jobs),
                    "innov_rms": innov_rms,
                    "grad_norm": grad_norm,
                }
            )

            print(
                f"ITER={iteration[0]:03d} "
                f"J={float(J):12.6f} "
                f"Jb={float(Jb):12.6f} "
            f"Jobs={float(Jobs):12.6f} "
                f"innov={innov_rms:10.6f} "
                f"|g|={grad_norm:12.6f}"
            )

            return (
                float(J),
                grad,
            )

        result = minimize(
            objective,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": max_iters,
            },
        )

        latent_analysis = tf.reshape(
            tf.convert_to_tensor(
                result.x,
                dtype=tf.float32,
            ),
            shape,
        )

        return (
            latent_analysis,
            result,
            history,
        )
