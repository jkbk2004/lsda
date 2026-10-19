#!/usr/bin/env python3

import sys
from pathlib import Path

import yaml
import numpy as np
import tensorflow as tf

from mantari.common import TEST_CONFIG

# --------------------------------------------------
# HRRRCast source imports
# --------------------------------------------------

HRRRCAST_SRC = (
    Path(__file__)
    .resolve()
    .parents[2]
    / "src"
)

sys.path.insert(
    0,
    str(HRRRCAST_SRC),
)

import fcst
from utils import setup_logging

fcst.logger = setup_logging("INFO")

from fcst import (  # noqa
    WeatherForecaster,
    ForecastModel,
    PreprocessedDataLoader,
)

# --------------------------------------------------
# Mantari imports
# --------------------------------------------------

from mantari.forecast_state_tf import (
    ForecastStateTF,
)

from mantari.input_builder_tf import (
    InputBuilderTF,
)

from mantari.diffusion_runtime_tf import (
    DiffusionRuntimeTF,
)

# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def stats(a, b):

    a = np.asarray(a)
    b = np.asarray(b)

    diff = a - b

    rmse = np.sqrt(
        np.mean(diff ** 2)
    )

    mae = np.mean(
        np.abs(diff)
    )

    bias = np.mean(diff)

    corr = np.corrcoef(
        a.ravel(),
        b.ravel(),
    )[0, 1]

    return (
        rmse,
        mae,
        bias,
        corr,
    )


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# --------------------------------------------------
# LOAD NPZ
# --------------------------------------------------

hrrr_loader = PreprocessedDataLoader(
    cfg["hrrr_npz"]
)

gfs_loader = PreprocessedDataLoader(
    cfg["gfs_npz"]
)

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

# --------------------------------------------------
# CHANNEL COUNTS
# --------------------------------------------------

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

gfs_channels = (
    gfs["model_input"].shape[-1]
)

static_channels = (
    hrrr["model_input"].shape[-1]
    - predicted_channels
)

# --------------------------------------------------
# LOAD OPERATIONAL MODEL
# --------------------------------------------------

MODEL_PATH = (
    cfg["forecast_engine"]
    .get(
        "model_path",
        None,
    )
)

if MODEL_PATH is None:
    raise RuntimeError(
        "forecast_engine.model_path missing "
        "from test.yaml"
    )

model = ForecastModel(
    MODEL_PATH
)

# --------------------------------------------------
# OPERATIONAL FORECASTER
# --------------------------------------------------

forecaster = WeatherForecaster(

    data_loader_hrrr=hrrr_loader,

    data_loader_gfs=gfs_loader,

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
# BUILD INPUT USING INPUTBUILDERTF
# --------------------------------------------------

state = ForecastStateTF(

    state_from_hour=tf.convert_to_tensor(
        hrrr["model_input"][
            ...,
            :predicted_channels
        ],
        dtype=tf.float32,
    ),

    forcing_input=tf.convert_to_tensor(
        gfs["model_input"],
        dtype=tf.float32,
    ),

    init_datetime=str(
        hrrr["init_datetime"]
    ),

    predicted_channels=predicted_channels,

    gfs_channels=gfs_channels,

    static_channels=static_channels,

    static_fields=tf.convert_to_tensor(
        hrrr["model_input"][
            ...,
            predicted_channels:
        ],
        dtype=tf.float32,
    ),
)

builder = InputBuilderTF()

X = builder.build_input(
    state,
    lead_hour=1,
)

# --------------------------------------------------
# SAME ANCHOR NOISE
# --------------------------------------------------

ny = X.shape[1]
nx = X.shape[2]

anchor_noise = tf.random.stateless_normal(
    shape=(
        1,
        ny,
        nx,
        predicted_channels,
    ),
    seed=[0, 0],
)

# --------------------------------------------------
# OPERATIONAL fcst.py PATH
# --------------------------------------------------

print()
print("=" * 80)
print("RUNNING fcst.py WeatherForecaster.predict()")
print("=" * 80)

y_fcst = forecaster.predict(
    model=model,
    X=X,
    members=[0],
    hour=1,
)

# --------------------------------------------------
# MANTARI DiffusionRuntimeTF
# --------------------------------------------------

print()
print("=" * 80)
print("RUNNING DiffusionRuntimeTF.predict()")
print("=" * 80)

runtime = DiffusionRuntimeTF(

    predicted_channels=predicted_channels,

    gfs_channels=gfs_channels,

    diffusion_sampler="dpmpp-2m",

    noise_rho=0.9,

)

y_runtime = runtime.predict(

    model=model.model,

    X=X,

    anchor_noise=anchor_noise,

    member=0,

    hour=1,

)

# --------------------------------------------------
# COMPARE
# --------------------------------------------------

rmse, mae, bias, corr = stats(
    y_runtime.numpy(),
    y_fcst.numpy(),
)

print()
print("=" * 80)
print("DIFFUSION PARITY")
print("=" * 80)

print(
    f"RMSE : {rmse:.10f}"
)

print(
    f"MAE  : {mae:.10f}"
)

print(
    f"BIAS : {bias:.10f}"
)

print(
    f"CORR : {corr:.10f}"
)

print()
print("=" * 80)

if rmse < 1e-5:

    print(
        "PASS : DiffusionRuntimeTF reproduces fcst.py"
    )

else:

    print(
        "FAIL : DiffusionRuntimeTF differs from fcst.py"
    )

print("=" * 80)
