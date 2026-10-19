import numpy as np
import pandas as pd
import tensorflow as tf


def compute_time_features(
    init_time,
    lead_hour,
):

    t = (
        pd.Timestamp(init_time)
        + pd.Timedelta(hours=lead_hour)
    )

    hour = np.float32(t.hour)
    doy = np.float32(t.dayofyear)

    return np.array([
        np.sin(2*np.pi*hour/24.0),
        np.cos(2*np.pi*hour/24.0),
        np.sin(2*np.pi*doy/365.0),
        np.cos(2*np.pi*doy/365.0),
        1.0,
        0.0,
        0.0,
    ], dtype=np.float32)


def build_date_encoding(
    init_time,
    lead_hour,
    ny,
    nx,
):

    enc = compute_time_features(
        init_time,
        lead_hour,
    )

    enc = tf.convert_to_tensor(
        enc,
        tf.float32,
    )

    enc = tf.reshape(
        enc,
        (1, 1, 1, 7),
    )

    return tf.broadcast_to(
        enc,
        (1, ny, nx, 7),
    )
