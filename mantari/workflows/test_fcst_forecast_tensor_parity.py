#!/usr/bin/env python3

import yaml
import numpy as np
import tensorflow as tf

from keras.models import load_model

from mantari.common import TEST_CONFIG

from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF
from mantari.diffusion_runtime_tf import DiffusionRuntimeTF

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
    static_fields=tf.convert_to_tensor(
        hrrr_input[..., predicted_channels:],
        dtype=tf.float32,
    ),
)

builder = InputBuilderTF()

X = builder.build_input(
    state,
    1,
)

model = load_model(
    cfg["forecast_engine"]["model_path"],
    compile=False,
)

runtime = DiffusionRuntimeTF(
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
)

anchor = tf.random.stateless_normal(
    [1, 267, 247, 138],
    seed=[0, 0],
)

a = runtime.predict(
    model=model,
    X=X,
    anchor_noise=anchor,
    member=0,
    hour=1,
).numpy()

b = runtime.predict(
    model=model,
    X=X,
    anchor_noise=anchor,
    member=0,
    hour=1,
).numpy()

diff = a - b

rmse = np.sqrt(
    np.mean(diff ** 2)
)

maxabs = np.max(
    np.abs(diff)
)

print("RMSE =", rmse)
print("MAXABS =", maxabs)

assert rmse < 1e-6
