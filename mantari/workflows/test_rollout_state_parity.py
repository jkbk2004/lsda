#!/usr/bin/env python3

import yaml
import numpy as np
import tensorflow as tf

from keras.models import load_model

from mantari.common import TEST_CONFIG

from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF
from mantari.diffusion_runtime_tf import DiffusionRuntimeTF

# --------------------------------------------------
# Config
# --------------------------------------------------

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# --------------------------------------------------
# Load inputs
# --------------------------------------------------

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

# --------------------------------------------------
# Mantari state
# --------------------------------------------------

state = ForecastStateTF(

    state_from_hour=tf.convert_to_tensor(
        hrrr_input[
            ...,
            :predicted_channels
        ],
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

    static_fields=tf.convert_to_tensor(
        hrrr_input[
            ...,
            predicted_channels:
        ],
        dtype=tf.float32,
    ),
)

# --------------------------------------------------
# Model
# --------------------------------------------------

model = load_model(
    cfg["forecast_engine"]["model_path"],
    compile=False,
)

# --------------------------------------------------
# Runtime
# --------------------------------------------------

builder = InputBuilderTF()

runtime = DiffusionRuntimeTF(
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
)

# --------------------------------------------------
# Initial state
# --------------------------------------------------

analysis = hrrr_input[
    ...,
    :predicted_channels
]

print()
print("=" * 80)
print("INITIAL ANALYSIS")
print("=" * 80)

print(
    "mean=",
    np.mean(analysis)
)

print(
    "std=",
    np.std(analysis)
)

# --------------------------------------------------
# Rollout
# --------------------------------------------------

for hour in [1, 2, 3]:

    print()
    print("#" * 80)
    print(f"HOUR {hour}")
    print("#" * 80)

    X = builder.build_input(
        state,
        hour,
    )

    anchor_noise = tf.random.stateless_normal(
        (
            1,
            X.shape[1],
            X.shape[2],
            predicted_channels,
        ),
        seed=[0, 0],
        dtype=tf.float32,
    )

    forecast = runtime.predict(
        model=model,
        X=X,
        anchor_noise=anchor_noise,
        member=0,
        hour=hour,
    )

    forecast = forecast.numpy()

    print()
    print("FORECAST")

    print(
        "mean=",
        np.mean(forecast)
    )

    print(
        "std=",
        np.std(forecast)
    )

    print(
        "min=",
        np.min(forecast)
    )

    print(
        "max=",
        np.max(forecast)
    )

    #
    # Compare forecast to current state
    #
    diff = (
        forecast
        - state.state_from_hour.numpy()
    )

    print()
    print("DELTA FROM state_from_hour")

    print(
        "RMSE=",
       np.sqrt(
            np.mean(diff ** 2)
        )
    )

    print(
        "MAXABS=",
        np.max(
            np.abs(diff)
        )
    )

    #
    # Operational 6-hour behavior
    #
    if hour % 6 == 0:

        print()
        print(
            "*** updating state_from_hour ***"
        )

        state.state_from_hour = (
            tf.convert_to_tensor(
                forecast,
                dtype=tf.float32,
            )
        )

    print()
    print("CURRENT STATE")

    print(
        "mean=",
        float(
            tf.reduce_mean(
                state.state_from_hour
            )
        )
    )

    print(
        "std=",
        float(
            tf.math.reduce_std(
                state.state_from_hour
            )
        )
    )

    np.save(
        f"state_from_hour_f{hour:02d}.npy",
        state.state_from_hour.numpy(),
    )

    np.save(
        f"forecast_f{hour:02d}.npy",
        forecast,
    )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
