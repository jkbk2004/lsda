#!/usr/bin/env python3

from pathlib import Path
import sys
import logging

import numpy as np
import tensorflow as tf
import xarray as xr
import yaml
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

from mantari.ls3dvar.latent_extractor import (
    extract_latent,
)

from mantari.ls3dvar.time_features import (
    build_temporal_encodings,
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

fcst.logger = logging.getLogger("x0_f01")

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

def extract_field(ds, var, level=None):

    x = ds[var]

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


class ModelWrapper:

    def __init__(self, model):
        self.model = model

    def predict(self, x):
        return self.model(
            x,
            training=False,
        )

def build_input_from_x0(
    x0_state,
    hrrr,
    gfs,
    lead_hour=1,
):

    hrrr_input = hrrr["model_input"]
    gfs_input = gfs["model_input"]

    predicted_channels = (
        len(hrrr["pl_vars"])
        * len(hrrr["levels"])
        + len(hrrr["sfc_vars"])
    )

    nlat = x0_state.shape[1]
    nlon = x0_state.shape[2]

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

    diffusion_channels = (
        tf.random.stateless_normal(
            shape=(
                1,
                nlat,
                nlon,
                predicted_channels,
            ),
            seed=[0, 0],
            dtype=tf.float32,
        ).numpy()
    )

    return np.concatenate(
        [
            x0_state,
            gfs_input[0:1],
            diffusion_channels,
            hrrr_input[..., predicted_channels:],
            date_encoding,
            step_encoding,
            lead_encoding,
        ],
        axis=-1,
    ).astype(np.float32)


with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

OUTDIR = Path(
    cfg["outputs"]["directory"]
)

reference_dir = Path(
    cfg["operational_reference_dir"]
)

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

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

wrapper = ModelWrapper(model)

latent_b, state = extract_latent(
    model,
    X,
)

runtime = FullLatentForecastRuntimeTF(
    model
)

x0_b = runtime.forecast_only(
    latent_b,
    state,
).numpy()

print()
print("=" * 80)
print("X0")
print("=" * 80)

print(
    "mean/std:",
    np.mean(x0_b),
    np.std(x0_b),
)

X_from_x0 = build_input_from_x0(
    x0_b,
    hrrr,
    gfs,
    lead_hour=1,
)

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

Xn = forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X_from_x0,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
).numpy()

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_pred = emulator.run(Xn)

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

print()
print("=" * 80)
print("X0 -> F01 PARITY")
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

    name = (
        variable
        if level is None
        else f"{variable}{level}"
    )

    print()
    print(name)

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
