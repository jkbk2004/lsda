#!/usr/bin/env python3

import sys
from pathlib import Path

import yaml
import numpy as np
import tensorflow as tf
import xarray as xr

from keras.models import load_model

from mantari.common import TEST_CONFIG

PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)

SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

import resnet

from mantari.forecast_state_tf import (
    ForecastStateTF,
)

from mantari.input_builder_tf import (
    InputBuilderTF,
)

from mantari.diffusion_runtime_tf import (
    DiffusionRuntimeTF,
)

from mantari.autoregressive_rollout_runtime_tf import (
    AutoRegressiveRolloutRuntimeTF,
)

from mantari.fcst_emulator import (
    ForecastEmulator,
)

# =====================================================
# SETTINGS
# =====================================================

LEAD = 3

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

def extract_field(ds, var):

    x = ds[var]

    if "lead_time" in x.dims:
        x = x.isel(lead_time=0)

    if "time" in x.dims:
        x = x.isel(time=0)

    return np.asarray(x)


def rmse(a, b):

    return np.sqrt(
        np.mean(
            (a - b) ** 2
        )
    )


def make_state(
    state_from_hour,
    gfs_input,
    hrrr,
    predicted_channels,
    gfs_channels,
    static_channels,
    static_fields,
):

    return ForecastStateTF(
        state_from_hour=tf.convert_to_tensor(
            state_from_hour,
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
            static_fields,
            dtype=tf.float32,
        ),
    )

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

print(
    "background:",
    background_state.shape,
)

print(
    "analysis:",
    analysis_state.shape,
)

print(
    "increment rms:",
    np.sqrt(
        np.mean(
            (analysis_state - background_state) ** 2
        )
    )
)

# =====================================================
# NPZ INPUTS
# =====================================================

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

static_fields = hrrr_input[
    ...,
    predicted_channels:
]

# =====================================================
# FORECAST STATES
# =====================================================

state_b = make_state(
    background_state,
    gfs_input,
    hrrr,
    predicted_channels,
    gfs_channels,
    static_channels,
    static_fields,
)

state_a = make_state(
    analysis_state,
    gfs_input,
    hrrr,
    predicted_channels,
    gfs_channels,
    static_channels,
    static_fields,
)

# =====================================================
# MODEL
# =====================================================

model = load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

builder = InputBuilderTF()

diffusion_runtime = DiffusionRuntimeTF(
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
)

# =====================================================
# BACKGROUND FORECAST
# =====================================================

print()
print("=" * 80)
print("BACKGROUND F03")
print("=" * 80)

runtime_b = AutoRegressiveRolloutRuntimeTF(
    model=model,
    input_builder=builder,
    diffusion_runtime=diffusion_runtime,
)

forecast_b = runtime_b.rollout(
    state_b,
    lead_hours=LEAD,
    member=0,
)

# =====================================================
# ANALYSIS FORECAST
# =====================================================

print()
print("=" * 80)
print("ANALYSIS F03")
print("=" * 80)

runtime_a = AutoRegressiveRolloutRuntimeTF(
    model=model,
    input_builder=builder,
    diffusion_runtime=diffusion_runtime,
)

forecast_a = runtime_a.rollout(
    state_a,
    lead_hours=LEAD,
    member=0,
)

# =====================================================
# EMULATOR
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_b = emulator.run(
    forecast_b.numpy()
)

ds_a = emulator.run(
    forecast_a.numpy()
)

# =====================================================
# SAVE OUTPUTS
# =====================================================

ds_b.to_netcdf(
    OUTDIR /
    "background_forecast_f03.nc"
)

ds_a.to_netcdf(
    OUTDIR /
    "analysis_forecast_f03.nc"
)

(
    ds_a - ds_b
).to_netcdf(
    OUTDIR /
    "analysis_increment_f03.nc"
)

# =====================================================
# OPERATIONAL REFERENCE
# =====================================================

ref_file = (
    reference_dir /
    "hrrrcast_m00_f03.nc"
)

ds_ref = xr.open_dataset(
    ref_file
)

print()
print("=" * 80)
print("OPERATIONAL COMPARISON")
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
