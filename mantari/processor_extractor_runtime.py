from __future__ import annotations

import tensorflow as tf


class ProcessorRuntime:
    """
    Operational processor runtime.

    Produces:

        processor_13_res_14_relu

    directly from the original graph.

    This is the trusted reference implementation.
    """

    def __init__(self, model):

        self.runtime = tf.keras.Model(
            inputs=model.input,
            outputs=[
                model.get_layer(
                    "encoder_2_maxpooling"
                ).output,

                model.get_layer(
                    "time_bn_relu_relu"
                ).output,

                model.get_layer(
                    "processor_13_res_14_relu"
                ).output,
            ],
        )

    def run(
        self,
        model_input,
    ):

        latent, time_vec, processor_output = (
            self.runtime(
                model_input,
                training=False,
            )
        )

        return {
            "latent": latent.numpy(),
            "time_vec": time_vec.numpy(),
            "processor_output":
                processor_output.numpy(),
        }
