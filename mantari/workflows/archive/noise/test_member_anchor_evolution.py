#!/usr/bin/env python3

import yaml
import numpy as np
import tensorflow as tf

from keras.models import load_model

from mantari.common import TEST_CONFIG

from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF
from mantari.diffusion_runtime_tf import DiffusionRuntimeTF
from mantari.autoregressive_rollout_runtime_tf import (
    AutoRegressiveRolloutRuntimeTF,
)

# --------------------------------------------------
# Config
# --------------------------------------------------

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# --------------------------------------------------
# Data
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
# State
# --------------------------------------------------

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

    static_fields=tf.convert_to_tensor(
        hrrr_input[..., predicted_channels:],
        dtype=tf.float32,
    ),
)

# --------------------------------------------------
# Model
# --------------------------------------------------

print()
print("=" * 80)
print("LOADING MODEL")
print("=" * 80)

model = load_model(
    cfg["forecast_engine"]["model_path"],
    compile=False,
)

print("model loaded")

# --------------------------------------------------
# Runtime
# --------------------------------------------------

builder = InputBuilderTF()

diffusion_runtime = DiffusionRuntimeTF(
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
)

runtime = AutoRegressiveRolloutRuntimeTF(
    model=model,
    input_builder=builder,
    diffusion_runtime=diffusion_runtime,
    trace=False,
)

# --------------------------------------------------
# Run forecast hours
# --------------------------------------------------

anchors = []

for hour in [1, 2, 3]:

    print()
    print("#" * 80)
    print(f"HOUR {hour}")
    print("#" * 80)

    forecast = runtime.forecast_hour(
        state,
        lead_hour=hour,
        member=0,
    )

    anchor = runtime.member_anchors[0]

    anchors.append(
        anchor.numpy()
    )

    print()
    print("FORECAST")

    print(
        "mean =",
        float(tf.reduce_mean(forecast))
    )

    print(
        "std =",
        float(tf.math.reduce_std(forecast))
    )

    print()
    print("ANCHOR")

    print(
        "mean =",
        float(tf.reduce_mean(anchor))
    )

    print(
        "std =",
        float(tf.math.reduce_std(anchor))
    )

    print(
        "sample =",
        anchor[0, 0, 0, :10].numpy()
    )

# --------------------------------------------------
# Compare anchor evolution
# --------------------------------------------------

def compare(name, a, b):

    diff = b - a

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    print(
        "RMSE =",
        np.sqrt(
            np.mean(diff ** 2)
        )
    )

    print(
        "MAXABS =",
        np.max(
            np.abs(diff)
        )
    )

compare(
    "ANCHOR H1 -> H2",
    anchors[0],
    anchors[1],
)

compare(
    "ANCHOR H2 -> H3",
    anchors[1],
    anchors[2],
)

compare(
    "ANCHOR H1 -> H3",
    anchors[0],
    anchors[2],
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
