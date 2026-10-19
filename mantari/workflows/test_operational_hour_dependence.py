#!/usr/bin/env python3

from pathlib import Path
import sys

import yaml
import numpy as np
import tensorflow as tf

from mantari.common import TEST_CONFIG

# --------------------------------------------------
# HRRRCast
# --------------------------------------------------

HRRRCAST_SRC = (
    Path(__file__).resolve().parents[2] / "src"
)

sys.path.insert(
    0,
    str(HRRRCAST_SRC),
)

import fcst

from fcst import (
    WeatherForecaster,
    PreprocessedDataLoader,
)

from utils import setup_logging

fcst.logger = setup_logging("INFO")

# --------------------------------------------------
# Mantari
# --------------------------------------------------

from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF

# --------------------------------------------------
# Config
# --------------------------------------------------

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# --------------------------------------------------
# Loaders
# --------------------------------------------------

loader_hrrr = PreprocessedDataLoader(
    cfg["hrrr_npz"]
)

loader_gfs = PreprocessedDataLoader(
    cfg["gfs_npz"]
)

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

builder = InputBuilderTF()

X = builder.build_input(
    state,
    1,
)

# --------------------------------------------------
# Model
# --------------------------------------------------

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    compile=False,
)

# --------------------------------------------------
# WeatherForecaster
# --------------------------------------------------

weather = WeatherForecaster(
    loader_hrrr,
    loader_gfs,
    num_members=1,
    members=[0],
    batch_size=1,
    use_diffusion=True,
    lead_hours=3,
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
    static_channels=static_channels,
)

# --------------------------------------------------
# Forecasts
# --------------------------------------------------

print()
print("=" * 80)
print("SAME INPUT")
print("=" * 80)

print(
    "input mean =",
    float(tf.reduce_mean(X))
)

y1 = np.asarray(
    weather.predict(
        model,
        X.numpy(),
        members=[0],
        hour=1,
    )
)

y2 = np.asarray(
    weather.predict(
        model,
        X.numpy(),
        members=[0],
        hour=2,
    )
)

y3 = np.asarray(
    weather.predict(
        model,
        X.numpy(),
        members=[0],
        hour=3,
    )
)

np.save("same_input_hour1.npy", y1)
np.save("same_input_hour2.npy", y2)
np.save("same_input_hour3.npy", y3)

# --------------------------------------------------
# Compare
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

    errs = []

    for c in range(a.shape[-1]):

        err = np.max(
            np.abs(
                diff[..., c]
            )
        )

        errs.append(
            (err, c)
        )

    errs.sort(
        reverse=True
    )

    print()
    print("TOP 20 CHANNELS")

    for err, c in errs[:20]:
        print(
            f"{c:3d} {err:.8f}"
        )

compare(
    "HOUR1 -> HOUR2",
    y1,
    y2,
)

compare(
    "HOUR2 -> HOUR3",
    y2,
    y3,
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
