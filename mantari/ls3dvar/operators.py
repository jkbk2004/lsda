import tensorflow as tf


def denormalize_t2m(
    forecast,
):
    T2M_MEAN = 288.07220458984375
    T2M_STD = 8.021387

    return (
        forecast[..., 123]
        * T2M_STD
        + T2M_MEAN
    )


def t2m_observation_operator(
    forecast,
    obs_y,
    obs_x,
):
    t2m = denormalize_t2m(
        forecast
    )

    return tf.gather_nd(
        t2m[0],
        tf.stack(
            [
                obs_y,
                obs_x,
            ],
            axis=1,
        ),
    )
