import yaml
import numpy as np
import tensorflow as tf

from mantari.common import TEST_CONFIG

from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

hrrr_input = hrrr["model_input"]
gfs_input = gfs["model_input"]

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

gfs_channels = gfs_input.shape[-1]

static_channels = (
    hrrr_input.shape[-1]
    - predicted_channels
)

state = ForecastStateTF(
    state_from_hour=tf.convert_to_tensor(
        hrrr_input[..., :predicted_channels],
        dtype=tf.float32,
    ),
    forcing_input=tf.convert_to_tensor(
        gfs_input,
        dtype=tf.float32,
    ),
    init_datetime=str(
        hrrr["init_datetime"]
    ),
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
    static_channels=static_channels,
    x_base_static=tf.convert_to_tensor(
        hrrr_input[..., predicted_channels:],
        dtype=tf.float32,
    ),
)

builder = InputBuilderTF()

for lead_hour in [1, 2, 3]:

    x_builder = builder.build_input(
        state,
        lead_hour,
    )

    print()
    print("=" * 80)
    print(f"LEAD={lead_hour}")
    print("=" * 80)

    print(
        "shape:",
        x_builder.shape,
    )

    print(
        "last channel mean:",
        float(
            tf.reduce_mean(
                x_builder[..., -1]
            )
        )
    )

    print(
        "lead encoding mean:",
        float(
            tf.reduce_mean(
                x_builder[..., -2]
            )
        )
    )
