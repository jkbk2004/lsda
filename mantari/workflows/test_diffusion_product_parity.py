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

from mantari.common import TEST_CONFIG
from mantari.ls3dvar.input_builder import (
    build_operational_input,
)
from mantari.fcst_emulator import (
    ForecastEmulator,
)

import src.fcst as fcst

from src.fcst import (
    WeatherForecaster,
    PreprocessedDataLoader,
)

# =====================================================
# LOGGER
# =====================================================

fcst.logger = logging.getLogger("parity")

if not fcst.logger.handlers:
    fcst.logger.addHandler(
        logging.StreamHandler()
    )

fcst.logger.setLevel(logging.INFO)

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
        "rmse": float(
            np.sqrt(
                np.mean(diff ** 2)
            )
        ),
        "mae": float(
            np.mean(
                np.abs(diff)
            )
        ),
        "bias": float(
            np.mean(diff)
        ),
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
# INPUT
# =====================================================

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
    compile=False,
    safe_mode=False,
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
# DIFFUSION FORECAST
# =====================================================

print()
print("=" * 80)
print("RUN DIFFUSION SAMPLER")
print("=" * 80)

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

print(
    "forecast shape:",
    forecast.shape,
)

print(
    "mean/std:",
    np.mean(forecast),
    np.std(forecast),
)

# =====================================================
# EMULATOR
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_pred = emulator.run(
    forecast
)

outfile = (
    OUTDIR /
    "diffusion_product.nc"
)

ds_pred.to_netcdf(
    outfile
)

print()
print(
    "saved:",
    outfile,
)

# =====================================================
# REFERENCE
# =====================================================

ref_file = (
    Path(
        cfg["operational_reference_dir"]
    )
    /
    "hrrrcast_m00_f01.nc"
)

ds_ref = xr.open_dataset(
    ref_file
)

# =====================================================
# METRICS
# =====================================================

FIELDS = [
    ("T2M", None),
    ("D2M", None),
    ("MSLMA", None),
    ("CAPE", None),
    ("TMP", 850),
    ("TMP", 700),
    ("TMP", 500),
]

rows = []

print()
print("=" * 80)
print("DIFFUSION PRODUCT PARITY")
print("=" * 80)

for variable, level in FIELDS:

    if variable not in ds_ref:
        continue

    if variable not in ds_pred:
        continue

    truth = extract_field(
        ds_ref,
        variable,
        level,
    )

    pred = extract_field(
        ds_pred,
        variable,
        level,
    )

    m = metrics(
        pred,
        truth,
    )

    name = (
        variable
        if level is None
        else f"{variable}{level}"
    )

    print()
    print(name)
    print(
        f"RMSE={m['rmse']:.4f} "
        f"MAE={m['mae']:.4f} "
        f"BIAS={m['bias']:.4f} "
        f"CORR={m['corr']:.4f}"
    )

    rows.append(
        {
            "variable": name,
            **m,
        }
    )

# =====================================================
# SAVE
# =====================================================

csv_file = (
    OUTDIR /
    "diffusion_product_parity.csv"
)

pd.DataFrame(rows).to_csv(
    csv_file,
    index=False,
)

print()
print(
    "saved:",
    csv_file,
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
