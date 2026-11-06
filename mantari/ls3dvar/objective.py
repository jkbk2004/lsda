import tensorflow as tf


def compute_cost(
    latent_current,
    latent_background,
    runtime,
    state,
    obs_y,
    obs_x,
    y_obs,
    sigma_obs,
    sigma_b,
    operator,
):
    """
    Backward-compatible observation cost.

    Works for either:
      - T2M only
      - D2M only
    """

    forecast = runtime.forecast_only(
        latent_current,
        state,
    )

    Hx = operator(
        forecast,
        obs_y,
        obs_x,
    )

    innovation = (
        Hx - y_obs
    )

    Jb = (
        0.5
        * tf.reduce_sum(
            (
                (
                    latent_current
                    - latent_background
                )
                / sigma_b
            ) ** 2
        )
    )

    Jo = (
        0.5
        * tf.reduce_sum(
            (
                innovation
                / sigma_obs
            ) ** 2
        )
    )

    J = Jb + Jo

    return (
        J,
        Jb,
        Jo,
        innovation,
        forecast,
    )
