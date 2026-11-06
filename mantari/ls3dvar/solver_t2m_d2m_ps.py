"""
mantari/ls3dvar/solver_t2m_d2m_ps.py

L-BFGS-B solver for J = Jb + JT2M + JD2M + JPS.

Changes vs previous version
---------------------------
* imports scipy.optimize.minimize (was missing)
* latent_first_guess: start point of the minimization, separate from
  latent_background.  Outer loops must keep latent_background FIXED (Jb is
  always measured from the original background) and only move the first
  guess; resetting the background each outer loop double-counts the obs.
* gradient of Jo is checked on its own: a broken TF graph (e.g. a decoder
  that calls .numpy()) would otherwise hide behind the Jb gradient.
"""
import numpy as np
import tensorflow as tf
from scipy.optimize import minimize


class LS3DVARSolver:

    def __init__(self, runtime):
        self.runtime = runtime

    def solve_t2m_d2m_ps(
        self,
        latent_background,
        state,
        # T2M
        t2m_obs_y, t2m_obs_x, t2m_y_obs, t2m_sigma_obs,
        # D2M
        d2m_obs_y, d2m_obs_x, d2m_y_obs, d2m_sigma_obs,
        # Pressure
        ps_obs_y, ps_obs_x, ps_y_obs, ps_sigma_obs,
        # Background
        sigma_b,
        # Operators
        t2m_operator, d2m_operator, pres_operator,
        # Cost function
        objective_function,
        # Optimization
        max_iters,
        latent_first_guess=None,
        grad_tol=1.0e-3,
        cost_tol=1.0e-4,
    ):
        shape = latent_background.shape
        latent_background = tf.convert_to_tensor(latent_background, tf.float32)
        first_guess = latent_background if latent_first_guess is None else latent_first_guess
        x0 = np.asarray(first_guess, np.float64).reshape(-1)

        history = []
        iteration = [0]
        best = {"J": np.inf, "x": x0.copy()}
        previous_cost = [None]

        def objective(x):
            latent = tf.reshape(tf.convert_to_tensor(x, tf.float32), shape)

            with tf.GradientTape(persistent=True) as tape:
                tape.watch(latent)
                J, Jb, JT2M, JD2M, JPS, innovation, _ = objective_function(
                    latent, latent_background, self.runtime, state,
                    t2m_obs_y, t2m_obs_x, t2m_y_obs, t2m_sigma_obs,
                    d2m_obs_y, d2m_obs_x, d2m_y_obs, d2m_sigma_obs,
                    ps_obs_y, ps_obs_x, ps_y_obs, ps_sigma_obs,
                    sigma_b,
                    t2m_operator, d2m_operator, pres_operator,
                )
                Jobs = JT2M + JD2M + JPS

            g_obs = tape.gradient(Jobs, latent)
            g = tape.gradient(J, latent)
            del tape
            if g_obs is None:
                raise RuntimeError(
                    "Jobs has no gradient w.r.t. the latent: the runtime breaks "
                    "the TF graph (numpy conversion). Use DecoderRuntimeTF.")

            grad = tf.reshape(g, [-1]).numpy().astype(np.float64)
            g_obs_norm = float(tf.norm(g_obs))
            innov_rms = float(tf.sqrt(tf.reduce_mean(innovation ** 2)))
            grad_norm = float(np.linalg.norm(grad))

            iteration[0] += 1
            J_float = float(J)
            if J_float < best["J"]:
                best["J"] = J_float
                best["x"] = x.copy()
            dJ = np.nan if previous_cost[0] is None else previous_cost[0] - J_float
            previous_cost[0] = J_float

            history.append({
                "iter": iteration[0], "J": J_float, "Jb": float(Jb),
                "JT2M": float(JT2M), "JD2M": float(JD2M), "JPS": float(JPS),
                "Jobs": float(Jobs), "innov_rms": innov_rms,
                "grad_norm": grad_norm, "grad_obs_norm": g_obs_norm, "dJ": dJ,
            })
            print(
                f"ITER={iteration[0]:03d} J={J_float:12.6f} Jb={float(Jb):12.6f} "
                f"JT2M={float(JT2M):12.6f} JD2M={float(JD2M):12.6f} "
                f"JPS={float(JPS):12.6f} innov={innov_rms:10.6f} "
                f"|g|={grad_norm:12.6e} |g_obs|={g_obs_norm:12.6e}"
            )

            if iteration[0] == 1 and g_obs_norm == 0.0:
                raise RuntimeError("grad Jobs == 0 at the first guess: no obs sensitivity.")
            if grad_norm < grad_tol and iteration[0] > 5:
                print(f"EARLY STOP: |g|={grad_norm:.6e}")
                raise StopIteration()
            if not np.isnan(dJ) and abs(dJ) < cost_tol and iteration[0] > 5:
                print(f"EARLY STOP: dJ={dJ:.6e}")
                raise StopIteration()

            return J_float, grad

        try:
            result = minimize(objective, x0, jac=True, method="L-BFGS-B",
                              options={"maxiter": max_iters})
        except StopIteration:
            class Result:
                pass
            result = Result()
            result.nit = iteration[0]
            result.success = True
            result.message = "early stop"

        latent_analysis = tf.reshape(tf.convert_to_tensor(best["x"], tf.float32), shape)
        return latent_analysis, result, history
