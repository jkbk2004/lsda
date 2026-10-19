#!/usr/bin/env python3

from pathlib import Path
import sys
import logging

import numpy as np
import tensorflow as tf
import yaml

PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)

SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

import resnet

from mantari.common import TEST_CONFIG

from mantari.ls3dvar.input_builder import (
    build_operational_input,
)

from mantari.ls3dvar.latent_extractor import (
    extract_latent,
)

from mantari.full_latent_forecast_runtime_tf import (
    FullLatentForecastRuntimeTF,
)

import src.fcst as fcst

from src.fcst import (
    WeatherForecaster,
    PreprocessedDataLoader,
)

# =====================================================
# LOGGER
# =====================================================

fcst.logger = logging.getLogger("x0_trace")

if not fcst.logger.handlers:
    fcst.logger.addHandler(
        logging.StreamHandler()
    )

fcst.logger.setLevel(logging.INFO)

# =====================================================
# CUSTOM OBJECTS
# =====================================================

CUSTOM_OBJECTS = {
    "CastLayer": resnet.CastLayer,
    "ChannelPoolAvg": resnet.ChannelPoolAvg,
    "ChannelSliceLayer": resnet.ChannelSliceLayer,
    "OutputMaskLayer": resnet.OutputMaskLayer,
    "RecomputeSubModel": resnet.RecomputeSubModel,
    "ReflectPadLayer": resnet.ReflectPadLayer,
    "SpatialGroupedLayer": resnet.SpatialGroupedLayer,
    "TimeCondLayer": resnet.TimeCondLayer,
    "UnpadLayer": resnet.UnpadLayer,
}

# =====================================================
# TRACE x0
# =====================================================

captured_x0 = {}

_original_dpmpp_2m = fcst.dpmpp_2m

def traced_dpmpp_2m(
    Xn,
    x0_t,
    ti,
    prev_x0=None,
    prev_h=None,
):

    #
    # save the very first x0_t
    #
    if "x0" not in captured_x0:

        captured_x0["x0"] = x0_t.numpy()

        print()
        print("=" * 80)
        print("CAPTURED X0_T")
        print("=" * 80)

        print(
            "mean/std:",
            float(tf.reduce_mean(x0_t)),
            float(tf.math.reduce_std(x0_t)),
        )

    return _original_dpmpp_2m(
        Xn,
        x0_t,
        ti,
        prev_x0=prev_x0,
        prev_h=prev_h,
    )

fcst.dpmpp_2m = traced_dpmpp_2m

# =====================================================
# HELPERS
# =====================================================

def compare(name, a, b):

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
    )[0,1]

    print()
    print(name)

    print(
        "RMSE :",
        float(rmse)
    )

    print(
        "MAE  :",
        float(mae)
    )

    print(
        "BIAS :",
        float(bias)
    )

    print(
        "CORR :",
        float(corr)
    )

# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# =====================================================
# INPUT
# =====================================================

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

X = build_operational_input(
    hrrr,
    gfs,
    lead_hour=1,
)

# =====================================================
# LOAD MODEL
# =====================================================

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

# =====================================================
# FORECAST_ONLY
# =====================================================

latent, state = extract_latent(
    model,
    X,
)

runtime = FullLatentForecastRuntimeTF(
    model
)

forecast_only_output = (
    runtime
    .forecast_only(
        latent,
        state,
    )
    .numpy()
)

print()
print("=" * 80)
print("FORECAST_ONLY")
print("=" * 80)

print(
    "mean/std:",
    np.mean(forecast_only_output),
    np.std(forecast_only_output),
)

# =====================================================
# FCST OBJECTS
# =====================================================

hrrr_loader = PreprocessedDataLoader(
    cfg["hrrr_npz"]
)

gfs_loader = PreprocessedDataLoader(
    cfg["gfs_npz"]
)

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

forecaster = WeatherForecaster(
    data_loader_hrrr=hrrr_loader,
    data_loader_gfs=gfs_loader,
    num_members=1,
    members=[0],
    batch_size=1,
    use_diffusion=True,
    lead_hours=1,
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
    static_channels=static_channels,
)

# =====================================================
# MODEL WRAPPER
# =====================================================

class ModelWrapper:

    def __init__(self, model):
        self.model = model

    def predict(self, x):
        return self.model(
            x,
            training=False,
        )

wrapper = ModelWrapper(model)

# =====================================================
# RUN DIFFUSION
# =====================================================

forecast = forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
)

forecast = forecast.numpy()

print()
print("=" * 80)
print("FINAL XN")
print("=" * 80)

print(
    "mean/std:",
    np.mean(forecast),
    np.std(forecast),
)

# =====================================================
# PARITY
# =====================================================

x0_t = captured_x0["x0"]

print()
print("=" * 80)
print("PARITY TESTS")
print("=" * 80)

compare(
    "forecast_only vs x0_t",
    forecast_only_output,
    x0_t,
)

compare(
    "forecast_only vs final Xn",
    forecast_only_output,
    forecast,
)

compare(
    "x0_t vs final Xn",
    x0_t,
    forecast,
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
