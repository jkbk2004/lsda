#!/usr/bin/env python3

from pathlib import Path
import sys
import logging

import numpy as np
import pandas as pd
import tensorflow as tf
import xarray as xr
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

import resnet

from mantari.common import TEST_CONFIG
from mantari.fcst_emulator import ForecastEmulator
from mantari.ls3dvar.time_features import (
    build_temporal_encodings,
)

import src.fcst as fcst

from src.fcst import (
    WeatherForecaster,
    PreprocessedDataLoader,
)

# =====================================================
# SETTINGS
# =====================================================

LEAD = 3

# =====================================================
# LOGGER
# =====================================================

fcst.logger = logging.getLogger("ls3dvar")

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

def extract_field(ds, variable):

    x = ds[variable]

    if "lead_time" in x.dims:
        x = x.isel(lead_time=0)

    if "time" in x.dims:
        x = x.isel(time=0)

    return np.asarray(x)


def rmse(a, b):

    return float(
        np.sqrt(
            np.mean(
                (a - b) ** 2
            )
        )
    )


def build_forecast_input(
    state_from_hour,
    hrrr,
    gfs,
    lead_hour,
):
    """
    Build operational 329-channel fcst.py input.
    """

    hrrr_input = hrrr["model_input"]
    gfs_input = gfs["model_input"]

    predicted_channels = (
        len(hrrr["pl_vars"])
        * len(hrrr["levels"])
        + len(hrrr["sfc_vars"])
    )

    nlat = state_from_hour.shape[1]
    nlon = state_from_hour.shape[2]

    init_time = pd.to_datetime(
        str(hrrr["init_datetime"])
    )

    valid_time = (
        init_time
        + pd.Timedelta(hours=lead_hour)
    )

    (
        date_encoding,
        step_encoding,
        lead_encoding,
    ) = build_temporal_encodings(
        valid_time=valid_time,
        lead_hour=lead_hour,
        nlat=nlat,
        nlon=nlon,
    )

    diffusion_channels = np.ones(
        (
            1,
            nlat,
            nlon,
            predicted_channels,
        ),
        dtype=np.float32,
    )

    X = np.concatenate(
        [
            state_from_hour,
            gfs_input[0:1],
            diffusion_channels,
            hrrr_input[..., predicted_channels:],
            date_encoding,
            step_encoding,
            lead_encoding,
        ],
        axis=-1,
    )

    return X.astype(np.float32)


class ModelWrapper:

    def __init__(self, model):
        self.model = model

    def predict(self, x):
        return self.model(
            x,
            training=False,
        )


def rollout_diffusion(
    initial_state,
    forecaster,
    wrapper,
    hrrr,
    gfs,
    lead_hours,
):
    """
    Autoregressive diffusion rollout:
        F00 -> F01 -> F02 -> ... -> FNN
    """

    state = initial_state.copy()

    for hour in range(1, lead_hours + 1):

        print()
        print("=" * 80)
        print(f"ROLLOUT F{hour:02d}")
        print("=" * 80)

        X = build_forecast_input(
            state,
            hrrr,
            gfs,
            lead_hour=hour,
        )

        state = forecaster.predict(
            wrapper,
            tf.convert_to_tensor(
                X,
                dtype=tf.float32,
            ),
            members=[0],
            hour=hour,
        ).numpy()

        print(
            "state mean/std:",
            float(np.mean(state)),
            float(np.std(state)),
        )

    return state


# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

OUTDIR = Path(
    cfg["outputs"]["directory"]
)

reference_dir = Path(
    cfg["operational_reference_dir"]
)

# =====================================================
# LOAD STATES
# =====================================================

background_state = np.load(
    OUTDIR / "forecast_background.npy"
)

analysis_state = np.load(
    OUTDIR / "forecast_analysis.npy"
)

print()
print("=" * 80)
print("INPUT STATES")
print("=" * 80)

print("background:", background_state.shape)
print("analysis  :", analysis_state.shape)

print(
    "increment rms:",
    np.sqrt(
        np.mean(
            (analysis_state - background_state) ** 2
        )
    )
)

# =====================================================
# NPZ
# =====================================================

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

# =====================================================
# MODEL
# =====================================================

print()
print("=" * 80)
print("LOAD MODEL")
print("=" * 80)

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

wrapper = ModelWrapper(model)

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

# =====================================================
# BACKGROUND F03
# =====================================================

forecaster_b = WeatherForecaster(
    data_loader_hrrr=hrrr_loader,
    data_loader_gfs=gfs_loader,
    num_members=1,
    members=[0],
    batch_size=1,
    use_diffusion=True,
    lead_hours=LEAD,
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
    static_channels=static_channels,
)

print()
print("=" * 80)
print("BACKGROUND F03")
print("=" * 80)

forecast_b = rollout_diffusion(
    background_state,
    forecaster_b,
    wrapper,
    hrrr,
    gfs,
    LEAD,
)

# =====================================================
# ANALYSIS F03
# =====================================================

forecaster_a = WeatherForecaster(
    data_loader_hrrr=hrrr_loader,
    data_loader_gfs=gfs_loader,
    num_members=1,
    members=[0],
    batch_size=1,
    use_diffusion=True,
    lead_hours=LEAD,
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
    static_channels=static_channels,
)

print()
print("=" * 80)
print("ANALYSIS F03")
print("=" * 80)

forecast_a = rollout_diffusion(
    analysis_state,
    forecaster_a,
    wrapper,
    hrrr,
    gfs,
    LEAD,
)

# =====================================================
# EMULATOR
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_b = emulator.run(
    forecast_b
)

ds_a = emulator.run(
    forecast_a
)

# =====================================================
# SAVE
# =====================================================

ds_b.to_netcdf(
    OUTDIR /
    "background_forecast_f03.nc"
)

ds_a.to_netcdf(
    OUTDIR /
    "analysis_forecast_f03.nc"
)

(ds_a - ds_b).to_netcdf(
    OUTDIR /
    "analysis_increment_f03.nc"
)

# =====================================================
# REFERENCE F03
# =====================================================

ds_ref = xr.open_dataset(
    reference_dir /
    "hrrrcast_m00_f03.nc"
)

# =====================================================
# COMPARISON
# =====================================================

print()
print("=" * 80)
print("OPERATIONAL F03 COMPARISON")
print("=" * 80)

for field in [
    "T2M",
    "D2M",
    "MSLMA",
    "CAPE",
]:

    bg_rmse = rmse(
        extract_field(ds_b, field),
        extract_field(ds_ref, field),
    )

    an_rmse = rmse(
        extract_field(ds_a, field),
        extract_field(ds_ref, field),
    )

    print()
    print(field)

    print(
        "background rmse:",
        bg_rmse,
    )

    print(
        "analysis rmse:",
        an_rmse,
    )

    if bg_rmse > 0:

        print(
            "improvement (%):",
            100.0
            * (bg_rmse - an_rmse)
            / bg_rmse,
        )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
