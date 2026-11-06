#!/usr/bin/env python3

from pathlib import Path
import sys
import logging

import numpy as np
import tensorflow as tf
import xarray as xr
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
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

fcst.logger = logging.getLogger("latent_f01")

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

    rmse = float(
        np.sqrt(
            np.nanmean(diff ** 2)
        )
    )

    mae = float(
        np.nanmean(
            np.abs(diff)
        )
    )

    bias = float(
        np.nanmean(diff)
    )

    corr = float(
        np.corrcoef(
            a.ravel(),
            b.ravel(),
        )[0, 1]
    )

    return {
        "rmse": rmse,
        "mae": mae,
        "bias": bias,
        "corr": corr,
    }


class ModelWrapper:

    def __init__(self, model):
        self.model = model

    def predict(self, x):
        return self.model(
            x,
            training=False,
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
# INPUTS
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
print("INPUT")
print("=" * 80)

print(
    "shape:",
    X.shape,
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

wrapper = ModelWrapper(model)

# =====================================================
# LATENT -> X0
# =====================================================

latent_b, state = extract_latent(
    model,
    X,
)

runtime = FullLatentForecastRuntimeTF(
    model
)

x0_t = runtime.forecast_only(
    latent_b,
    state,
).numpy()

print()
print("=" * 80)
print("X0_T")
print("=" * 80)

print(
    "shape:",
    x0_t.shape,
)

print(
    "mean/std:",
    np.mean(x0_t),
    np.std(x0_t),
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
# OPERATIONAL F01
# =====================================================

print()
print("=" * 80)
print("RUN F01")
print("=" * 80)

Xn = forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
).numpy()

print(
    "mean/std:",
    np.mean(Xn),
    np.std(Xn),
)

# =====================================================
# EMULATOR
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_pred = emulator.run(
    Xn
)

pred_file = (
    OUTDIR /
    "latent_f01_prediction.nc"
)

ds_pred.to_netcdf(
    pred_file
)

print()
print(
    "saved:",
    pred_file,
)

# =====================================================
# REFERENCE
# =====================================================

ds_ref = xr.open_dataset(
    reference_dir /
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

# =====================================================
# METRICS
# =====================================================

print()
print("=" * 80)
print("F01 PARITY")
print("=" * 80)

for variable, level in FIELDS:

    if variable not in ds_ref:
        continue

    if variable not in ds_pred:
        continue

    ref = extract_field(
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
        ref,
    )

    label = (
        variable
        if level is None
        else f"{variable}{level}"
    )

    print()
    print(label)

    print(
        f"RMSE={m['rmse']:.6f} "
        f"MAE={m['mae']:.6f} "
        f"BIAS={m['bias']:.6f} "
        f"CORR={m['corr']:.6f}"
    )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
