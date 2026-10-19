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

from mantari.ls3dvar.time_features import (
    build_temporal_encodings,
)

import src.fcst as fcst

from src.fcst import (
    WeatherForecaster,
    PreprocessedDataLoader,
)

# =====================================================
# LOGGER
# =====================================================

fcst.logger = logging.getLogger("compat")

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
# HELPERS
# =====================================================

def build_state_input(
    state_from_hour,
    hrrr,
    gfs,
    lead_hour,
):
    hrrr_input = hrrr["model_input"]
    gfs_input = gfs["model_input"]

    predicted_channels = (
        len(hrrr["pl_vars"])
        * len(hrrr["levels"])
        + len(hrrr["sfc_vars"])
    )

    nlat = state_from_hour.shape[1]
    nlon = state_from_hour.shape[2]

    init_time = np.datetime64(
        str(hrrr["init_datetime"])
    )

    import pandas as pd

    valid_time = (
        pd.to_datetime(str(init_time))
        + pd.Timedelta(hours=lead_hour)
    )

    (
        date_encoding,
        step_encoding,
        lead_encoding,
    ) = build_temporal_encodings(
        valid_time,
        lead_hour,
        nlat,
        nlon,
    )

    diffusion = np.ones(
        (
            1,
            nlat,
            nlon,
            predicted_channels,
        ),
        dtype=np.float32,
    )

    return np.concatenate(
        [
            state_from_hour,
            gfs_input[0:1],
            diffusion,
            hrrr_input[..., predicted_channels:],
            date_encoding,
            step_encoding,
            lead_encoding,
        ],
        axis=-1,
    ).astype(np.float32)

# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# =====================================================
# LOAD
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
# MODEL
# =====================================================

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

# =====================================================
# RAW FORECAST_ONLY
# =====================================================

latent, state = extract_latent(
    model,
    X,
)

runtime = FullLatentForecastRuntimeTF(
    model,
)

forecast_only_state = runtime.forecast_only(
    latent,
    state,
).numpy()

print()
print("=" * 80)
print("FORECAST_ONLY STATE")
print("=" * 80)

print(
    forecast_only_state.shape,
)

print(
    np.mean(forecast_only_state),
    np.std(forecast_only_state),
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

class Wrapper:

    def __init__(self, model):
        self.model = model

    def predict(self, x):
        return self.model(
            x,
            training=False,
        )

wrapper = Wrapper(model)

# =====================================================
# OPERATIONAL F01
# =====================================================

operational_f01 = forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
).numpy()

print()
print("=" * 80)
print("OPERATIONAL F01")
print("=" * 80)

print(
    np.mean(operational_f01),
    np.std(operational_f01),
)

# =====================================================
# REUSE forecast_only AS STATE
# =====================================================

X2 = build_state_input(
    forecast_only_state,
    hrrr,
    gfs,
    lead_hour=2,
)

forecast_from_forecastonly = forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X2,
        dtype=tf.float32,
    ),
    members=[0],
    hour=2,
).numpy()

print()
print("=" * 80)
print("FORECAST_FROM_FORECASTONLY")
print("=" * 80)

print(
    np.mean(forecast_from_forecastonly),
    np.std(forecast_from_forecastonly),
)

# =====================================================
# COMPARE
# =====================================================

diff = (
    forecast_from_forecastonly
    - operational_f01
)

rmse = np.sqrt(
    np.mean(diff ** 2)
)

corr = np.corrcoef(
    forecast_from_forecastonly.ravel(),
    operational_f01.ravel(),
)[0, 1]

print()
print("=" * 80)
print("COMPATIBILITY TEST")
print("=" * 80)

print("RMSE :", rmse)
print("CORR :", corr)
print(
    "MAXABS:",
    np.max(np.abs(diff))
)
