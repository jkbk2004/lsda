# mantari/autoregressive_forecast_runtime_tf.py

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf

from mantari.full_latent_forecast_runtime_tf import (
    FullLatentForecastRuntimeTF,
)


@dataclass
class ForecastStateTF:

    time_vec: tf.Tensor

    skip0: tf.Tensor
    skip1: tf.Tensor

    processed: tf.Tensor

    diff_inputs_scaled: tf.Tensor
    noised_input_slice: tf.Tensor

    forcing_input: tf.Tensor

    init_datetime: str

    predicted_channels: int
    gfs_channels: int


class AutoRegressiveForecastRuntimeTF:

    """
    TensorFlow-native forecast runtime.

    Mirrors fcst.py autoregressive_rollout()
    for lead hours < rollout_hour.

    Fully differentiable.
    """

    def __init__(
        self,
        model,
        rollout_hour=6,
    ):

        self.runtime = (
            FullLatentForecastRuntimeTF(
                model
            )
        )

        self.rollout_hour = (
            rollout_hour
        )

    # --------------------------------------------------
    # time features
    # --------------------------------------------------

    @staticmethod
    def compute_time_features(
        init_datetime,
        lead_hour,
    ):

        t = (
            pd.Timestamp(
                init_datetime
            )
            +
            pd.Timedelta(
                hours=int(
                    lead_hour
                )
            )
        )

        hour = (
            np.float32(
                t.hour
            )
        )

        doy = (
            np.float32(
                t.dayofyear
            )
        )

        enc = np.array(
            [
                np.sin(
                    2.0 * np.pi *
                    hour / 24.0
                ),

                np.cos(
                    2.0 * np.pi *
                    hour / 24.0
                ),

                np.sin(
                    2.0 * np.pi *
                    doy / 365.0
                ),

                np.cos(
                    2.0 * np.pi *
                    doy / 365.0
                ),

                1.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )

        return enc

    # --------------------------------------------------
    # encoding fields
    # --------------------------------------------------

    def make_date_encoding(
        self,
        state,
        lead_hour,
    ):

        enc = (
            self.compute_time_features(
                state.init_datetime,
                lead_hour,
            )
        )

        h = (
            state.processed.shape[1]
        )

        w = (
            state.processed.shape[2]
        )

        enc = tf.convert_to_tensor(
            enc,
            dtype=tf.float32,
        )

        enc = tf.reshape(
            enc,
            (
                1,
                1,
                1,
                7,
            ),
        )

        return tf.broadcast_to(
            enc,
            (
                1,
                h,
                w,
                7,
            ),
        )

    def make_lead_encoding(
        self,
        state,
        lead_hour,
    ):

        h = (
            state.processed.shape[1]
        )

        w = (
            state.processed.shape[2]
        )

        step = (
            float(
                lead_hour
            )
            /
            float(
                self.rollout_hour
            )
        )

        return tf.fill(
            (
                1,
                h,
                w,
                1,
            ),
            tf.constant(
                step,
                tf.float32,
            ),
        )

    # --------------------------------------------------
    # forcing
    # --------------------------------------------------

    def forcing_slice(
        self,
        state,
        lead_hour,
    ):

        idx = max(
            0,
            lead_hour - 1,
        )

        idx = min(
            idx,
            state.forcing_input.shape[0]
            - 1,
        )

        return (
            state.forcing_input[
                idx:idx + 1
            ]
        )

    # --------------------------------------------------
    # forecast
    # --------------------------------------------------

    def forecast_hour(
        self,
        latent,
        state,
        lead_hour,
    ):

        #
        # Current implementation:
        #
        # For F01-F05
        # fcst.py does not yet update
        # state_from_hour.
        #
        # So latent + skips stay fixed.
        #

        date_encoding = (
            self.make_date_encoding(
                state,
                lead_hour,
            )
        )

        lead_encoding = (
            self.make_lead_encoding(
                state,
                lead_hour,
            )
        )

        forcing = (
            self.forcing_slice(
                state,
                lead_hour,
            )
        )

        #
        # Future
        #
        # insert forcing/date/lead
        # into runtime state
        #
        # once ProcessorRuntimeTF
        # exposes dynamic inputs.
        #

        return (
            self.runtime
            .forecast_only(
                latent,
                {
                    "time_vec":
                        state.time_vec,

                    "skip0":
                        state.skip0,

                    "skip1":
                        state.skip1,

                    "processed":
                        state.processed,

                    "diff_inputs_scaled":
                        state.diff_inputs_scaled,

                    "noised_input_slice":
                        state.noised_input_slice,

                    #
                    # placeholders
                    #

                    "date_encoding":
                        date_encoding,

                    "lead_encoding":
                        lead_encoding,

                    "forcing":
                        forcing,
                },
            )
        )

    # --------------------------------------------------
    # rollout
    # --------------------------------------------------

    def rollout(
        self,
        latent,
        state,
        lead_hours,
    ):

        forecast = None

        for hour in range(
            1,
            lead_hours + 1,
        ):

            forecast = (
                self.forecast_hour(
                    latent,
                    state,
                    hour,
                )
            )

        return forecast
