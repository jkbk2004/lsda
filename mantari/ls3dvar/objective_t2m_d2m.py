# mantari/ls3dvar/objective_t2m_d2m.py

import tensorflow as tf


def compute_cost_t2m_d2m(
    latent_current,
    latent_background,
    runtime,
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
):

    forecast = runtime.forecast_only(
        latent_current,
        state,
    )

    hx_t2m = t2m_operator(
        forecast,
        t2m_obs_y,
        t2m_obs_x,
    )

    hx_d2m = d2m_operator(
        forecast,
        d2m_obs_y,
        d2m_obs_x,
    )

    innov_t2m = (
        hx_t2m - t2m_y_obs
    )

    innov_d2m = (
        hx_d2m - d2m_y_obs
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

    JT2M = (
        0.5
        * tf.reduce_sum(
            (
                innov_t2m
                / t2m_sigma_obs
            ) ** 2
        )
    )

    JD2M = (
        0.5
        * tf.reduce_sum(
            (
                innov_d2m
                / d2m_sigma_obs
            ) ** 2
        )
    )

    J = (
        Jb
        + JT2M
        + JD2M
    )

    innovation = tf.concat(
        [
            innov_t2m,
            innov_d2m,
        ],
        axis=0,
    )

    return (
        J,
        Jb,
        JT2M + JD2M,
        innovation,
        forecast,
    )
