#!/usr/bin/env python3

from pathlib import Path
import sys

import yaml
import numpy as np
import tensorflow as tf
import xarray as xr
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

import resnet

from mantari.common import TEST_CONFIG
from mantari.ls3dvar.input_builder import (
    build_operational_input,
)
from mantari.fcst_emulator import (
    ForecastEmulator,
)

# fcst.py classes
from fcst import (
    ForecastModel,
    WeatherForecaster,
    PreprocessedDataLoader,
)

# =====================================================
# HELPERS
# =====================================================

def extract_field(ds, variable, level=None):

    x = ds[variable]

    if "lead_time" in x.dims:
        x = x.isel(lead_time=0)

    if "time" in x.dims:
        x = x.isel(time=0)

    if level is not None and "level" in x.dims:
        x = x.sel(level=level)

    return np.asarray(x).squeeze()


def metrics(a, b):

    diff = a - b

    return {
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.mean(np.abs(diff))),
        "bias": float(np.mean(diff)),
        "corr": float(
            np.corrcoef(
                a.ravel(),
                b.ravel(),
            )[0, 1]
        ),
    }

# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

OUTDIR = Path(
    cfg["outputs"]["directory"]
)

# =====================================================
# MODEL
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

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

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

print()
print("=" * 80)
print("RAW MODEL")
print("=" * 80)

y_model = model(
    X,
    training=False,
).numpy()

print(
    "model mean/std:",
    np.mean(y_model),
    np.std(y_model),
)

# =====================================================
# FCST.PY OBJECTS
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
# DIFFUSION SAMPLER
# =====================================================

class Wrapper:
    def __init__(self, model):
        self.model = model

    def predict(self, x):
        return self.model(
            x,
            training=False,
        )

wrapper = Wrapper(model)

print()
print("=" * 80)
print("DIFFUSION PREDICT")
print("=" * 80)

y_diffusion = forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
)

y_diffusion = y_diffusion.numpy()

print(
    "diffusion mean/std:",
    np.mean(y_diffusion),
    np.std(y_diffusion),
)

# =====================================================
# MODEL VS DIFFUSION
# =====================================================

diff = y_diffusion - y_model

print()
print("=" * 80)
print("MODEL VS DIFFUSION")
print("=" * 80)

print(
    "rmse:",
    np.sqrt(np.mean(diff**2))
)

print(
    "mae:",
    np.mean(np.abs(diff))
)

print(
    "bias:",
    np.mean(diff)
)

print(
    "corr:",
    np.corrcoef(
        y_diffusion.ravel(),
        y_model.ravel(),
    )[0,1]
)

# =====================================================
# EMULATE
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_diff = emulator.run(
    y_diffusion
)

outfile = (
    OUTDIR /
    "diffusion_sampler_output.nc"
)

ds_diff.to_netcdf(outfile)

print()
print("saved:", outfile)

# =====================================================
# COMPARE TO F01
# =====================================================

ref = xr.open_dataset(
    Path(
        cfg["operational_reference_dir"]
    ) /
    "hrrrcast_m00_f01.nc"
)

FIELDS = [
    ("T2M", None),
    ("D2M", None),
    ("MSLMA", None),
    ("CAPE", None),
    ("TMP", 850),
    ("TMP", 700),
    ("TMP", 500),
]

print()
print("=" * 80)
print("DIFFUSION VS OPERATIONAL F01")
print("=" * 80)

rows = []

for variable, level in FIELDS:

    if variable not in ref:
        continue

    if variable not in ds_diff:
        continue

    truth = extract_field(
        ref,
        variable,
        level,
    )

    pred = extract_field(
        ds_diff,
        
