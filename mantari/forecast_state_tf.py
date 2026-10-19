from dataclasses import dataclass

import tensorflow as tf


@dataclass
class ForecastStateTF:
    """
    Mirrors the operational model input layout used in fcst.py.

    Operational tensor:

        predicted_state      138
        gfs_forcing           42
        diffusion_channels   138
        static                 2
        date                   7
        step                   1
        lead                   1

        total = 329
    """

    state_from_hour: tf.Tensor

    forcing_input: tf.Tensor

    init_datetime: str

    predicted_channels: int
    gfs_channels: int
    static_channels: int

    static_fields: tf.Tensor
