import tensorflow as tf


def compute_cost_t2m_d2m_ps(
    latent_current,
    latent_background,
    runtime,
    state,

    #
    # T2M
    #
    t2m_obs_y,
    t2m_obs_x,
    t2m_y_obs,
    t2m_sigma_obs,

    #
    # D2M
    #
    d2m_obs_y,
    d2m_obs_x,
    d2m_y_obs,
    d2m_sigma_obs,

    #
    # Surface Pressure
    #
    ps_obs_y,
    ps_obs_x,
    ps_y_obs,
    ps_sigma_obs,

    #
    # Background
    #
    sigma_b,

    #
    # Operators
    #
    t2m_operator,
    d2m_operator,
    pres_operator,
):
    """
    J = Jb + JT2M + JD2M + JPS
    """

    forecast = runtime.forecast_only(
        latent_current,
        state,
    )

    # =================================================
    # Observation Operators
    # =================================================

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

    hx_ps = pres_operator(
        forecast,
        ps_obs_y,
        ps_obs_x,
    )

    # =================================================
    # Innovations
    # =================================================

    innov_t2m = (
        hx_t2m
        - t2m_y_obs
    )

    innov_d2m = (
        hx_d2m
        - d2m_y_obs
    )

    innov_ps = (
        hx_ps
        - ps_y_obs
    )

    # =================================================
    # Background Term
    # =================================================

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

    # =================================================
    # T2M Cost
    # =================================================

    JT2M = (
        0.5
        * tf.reduce_sum(
            (
                innov_t2m
                / t2m_sigma_obs
            ) ** 2
        )
    )

    # =================================================
    # D2M Cost
    # =================================================

    JD2M = (
        0.5
        * tf.reduce_sum(
            (
                innov_d2m
                / d2m_sigma_obs
            ) ** 2
        )
    )

    # =================================================
    # Pressure Cost
    # =================================================

    JPS = (
        0.5
        * tf.reduce_sum(
            (
                innov_ps
                / ps_sigma_obs
            ) ** 2
        )
    )

    # =================================================
    # Observation Cost
    # =================================================

    Jobs = (
        JT2M
        + JD2M
        + JPS
    )

    # =================================================
    # Total Cost
    # =================================================

    J = (
        Jb
        + Jobs
    )

    # =================================================
    # Combined Innovation Vector
    # =================================================

    innovation = tf.concat(
        [
            innov_t2m,
            innov_d2m,
            innov_ps,
        ],
        axis=0,
    )

    return (
        J,
        Jb,
        JT2M,
        JD2M,
        JPS,
        innovation,
        forecast,
    )
