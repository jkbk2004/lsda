from pathlib import Path
import sys

HRRRCAST_SRC = (
    Path(__file__).resolve().parents[1]
    / "src"
)

if str(HRRRCAST_SRC) not in sys.path:
    sys.path.insert(
        0,
        str(HRRRCAST_SRC),
    )

from diffusion_params import (
    NUM_DIFFUSION_STEPS,
    NUM_INFERENCE_STEPS,
    INFERENCE_STEPS,
    compute_epsilon,
    ddpm,
    ddim,
    ddim_heun,
    dpmpp_2m,
)

from fcst import make_noise

import tensorflow as tf

class DiffusionRuntimeTF:
    """
    TensorFlow-native diffusion inference runtime.

    Mirrors:

        WeatherForecaster.predict()

    from fcst.py

    but contains no I/O and remains
    GradientTape-friendly.
    """

    def __init__(
        self,
        predicted_channels: int,
        gfs_channels: int,
        diffusion_sampler: str = "dpmpp-2m",
        noise_rho: float = 0.9,
    ):
        self.predicted_channels = (
            predicted_channels
        )

        self.gfs_channels = (
            gfs_channels
        )

        self.diffusion_sampler = (
            diffusion_sampler
        )

        self.noise_rho = (
            noise_rho
        )

    # --------------------------------------------------
    # Noise generation
    # --------------------------------------------------

    def generate_noise(
        self,
        anchor_noise: tf.Tensor,
        member: int,
        hour: int,
    ) -> tf.Tensor:

        return make_noise(
            anchor_noise,
            hour,
            member,
            self.noise_rho,
        )

    # --------------------------------------------------
    # Diffusion input builder
    # --------------------------------------------------

    def build_diffusion_input(
        self,
        X: tf.Tensor,
        X_noisy: tf.Tensor,
        step_t: tf.Tensor,
    ) -> tf.Tensor:

        start = (
            self.predicted_channels
            +
            self.gfs_channels
        )

        step_encoding = tf.fill(
            tf.concat(
                [
                    tf.shape(X)[:-1],
                    [1],
                ],
                axis=0,
            ),
            tf.cast(
                step_t
                /
                NUM_DIFFUSION_STEPS,
                X.dtype,
            ),
        )

        return tf.concat(

            [
                X[:, :, :, :start],

                X_noisy,

                X[
                    :,
                    :,
                    :,
                    start
                    + self.predicted_channels:
                    -2
                ],

                step_encoding,

                X[:, :, :, -1:],
            ],

            axis=-1,

        )

    # --------------------------------------------------
    # Predict x0 + epsilon
    # --------------------------------------------------

    def predict_x0_and_epsilon(
        self,
        model,
        X,
        X_noisy,
        step_t,
    ):

        X_model = (
            self.build_diffusion_input(
                X,
                X_noisy,
                step_t,
            )
        )

        x0_pred = model(
            X_model,
            training=False,
        )

        epsilon = (
            compute_epsilon(
                X_noisy,
                x0_pred,
                step_t,
            )
        )

        return (
            x0_pred,
            epsilon,
        )

    # --------------------------------------------------
    # Main sampler
    # --------------------------------------------------

    def predict(
        self,
        model,
        X,
        anchor_noise,
        member,
        hour,
    ):
        """
        Equivalent to:

            WeatherForecaster.predict()

        diffusion branch.
        """

        Xn = self.generate_noise(
            anchor_noise,
            member,
            hour,
        )

        prev_x0 = None
        prev_h = None

        for t_ in range(
            NUM_INFERENCE_STEPS
        ):

            ti = (
                NUM_INFERENCE_STEPS
                - 1
                - t_
            )

            t = (
                INFERENCE_STEPS[ti]
            )

            (
                x0_t,
                epsilon_t,
            ) = (
                self.predict_x0_and_epsilon(
                    model,
                    X,
                    Xn,
                    t,
                )
            )

            #
            # Final step
            #

            if ti == 0:

                Xn = x0_t

                continue

            #
            # DDIM-Heun
            #

            if (
                self.diffusion_sampler
                ==
                "ddim-heun"
            ):

                x_tm1_pred = ddim(
                    Xn,
                    epsilon_t,
                    ti,
                    seed=member,
                    eta=0.0,
                )

                tm1 = (
                    INFERENCE_STEPS[
                        ti - 1
                    ]
                )

                (
                    _,
                    epsilon_tm1,
                ) = (
                    self.predict_x0_and_epsilon(
                        model,
                        X,
                        x_tm1_pred,
                        tm1,
                    )
                )

                Xn = ddim_heun(
                    Xn,
                    epsilon_t,
                    epsilon_tm1,
                    ti,
                    seed=member,
                    eta=0.0,
                )

            #
            # DPM++ 2M
            #

            elif (
                self.diffusion_sampler
                ==
                "dpmpp-2m"
            ):

                (
                    Xn,
                    prev_x0,
                    prev_h,
                ) = (
                    dpmpp_2m(
                        Xn,
                        x0_t,
                        ti,
                        prev_x0=prev_x0,
                        prev_h=prev_h,
                    )
                )

            #
            # DDIM
            #

            elif (
                self.diffusion_sampler
                ==
                "ddim"
            ):

                Xn = ddim(
                    Xn,
                    epsilon_t,
                    ti,
                    seed=member,
                    eta=0.0,
                )

            #
            # DDPM
            #

            else:

                Xn = ddpm(
                    Xn,
                    epsilon_t,
                    ti,
                    seed=member,
                )

        return Xn
