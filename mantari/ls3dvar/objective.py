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

    return (
        Jb + Jo,
        Jb,
        Jo,
        innovation,
        forecast,
    )
