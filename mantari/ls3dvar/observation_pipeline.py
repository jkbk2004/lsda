import tensorflow as tf

from mantari.observation_provider import (
    ObservationProvider,
)

from mantari.station_mapper import (
    build_station_indices,
)


def load_observations(
    cfg,
):
    provider = ObservationProvider()

    obs_set = provider.from_config(
        cfg
    )

    obs_y, obs_x = build_station_indices(
        obs_set,
        cfg["hrrr_npz"],
    )

    return (
        obs_set,
        tf.constant(
            obs_y,
            dtype=tf.int32,
        ),
        tf.constant(
            obs_x,
            dtype=tf.int32,
        ),
    )
