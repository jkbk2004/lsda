import tensorflow as tf


def rms(x):

    return float(
        tf.sqrt(
            tf.reduce_mean(
                x ** 2
            )
        )
    )


def summarize_innovations(
    innovation_b,
    innovation_a,
):

    bg_rms = rms(
        innovation_b
    )

    an_rms = rms(
        innovation_a
    )

    bg_mae = float(
        tf.reduce_mean(
            tf.abs(
                innovation_b
            )
        )
    )

    an_mae = float(
        tf.reduce_mean(
            tf.abs(
                innovation_a
            )
        )
    )

    bg_bias = float(
        tf.reduce_mean(
            innovation_b
        )
    )

    an_bias = float(
        tf.reduce_mean(
            innovation_a
        )
    )

    return {

        "background_rms":
            bg_rms,

        "analysis_rms":
            an_rms,

        "background_mae":
            bg_mae,

        "analysis_mae":
            an_mae,

        "background_bias":
            bg_bias,

        "analysis_bias":
            an_bias,

        "improvement_pct":
            100.0
            * (bg_rms - an_rms)
            / bg_rms,
    }
