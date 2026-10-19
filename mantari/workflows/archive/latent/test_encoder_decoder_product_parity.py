#!/usr/bin/env python3

from pathlib import Path
import sys

import yaml
import numpy as np
import pandas as pd
import tensorflow as tf
import xarray as xr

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

from mantari.fcst_emulator import (
    ForecastEmulator,
)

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

    if (
        level is not None
        and "level" in x.dims
    ):
        x = x.sel(level=level)

    return np.asarray(x).squeeze()


def metrics(a, b):

    diff = a - b

    return {
        "rmse":
            float(
                np.sqrt(
                    np.nanmean(
                        diff ** 2
                    )
                )
            ),

        "mae":
            float(
                np.nanmean(
                    np.abs(diff)
                )
            ),

        "bias":
            float(
                np.nanmean(diff)
            ),

        "corr":
            float(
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

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

# =====================================================
# LOAD MODEL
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
)

# =====================================================
# ENCODE
# =====================================================

latent_b, runtime_state = (
    extract_latent(
        model,
        X,
    )
)

print()
print(
    "latent shape:",
    latent_b.shape,
)

# =====================================================
# DECODE
# =====================================================

runtime = (
    FullLatentForecastRuntimeTF(
        model
    )
)

forecast = runtime.forecast_only(
    latent_b,
    runtime_state,
)

forecast = (
    forecast.numpy()
)

print(
    "forecast shape:",
    forecast.shape,
)

# =====================================================
# EMULATE PRODUCTS
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_recon = emulator.run(
    forecast
)

recon_file = (
    OUTDIR /
    "encoder_decoder_reconstructed.nc"
)

ds_recon.to_netcdf(
    recon_file
)

print()
print(
    "saved:",
    recon_file,
)

# =====================================================
# OPERATIONAL REFERENCE
# =====================================================

reference_file = (
    Path(
        cfg["operational_reference_dir"]
    )
    /
    "hrrrcast_m00_f01.nc"
)

ds_ref = xr.open_dataset(
    reference_file
)

# =====================================================
# METRICS
# =====================================================

rows = []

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
print("PRODUCT PARITY")
print("=" * 80)

for variable, level in FIELDS:

    if variable not in ds_ref:
        continue

    if variable not in ds_recon:
        continue

    ref = extract_field(
        ds_ref,
        variable,
        level,
    )

    recon = extract_field(
        ds_recon,
        variable,
        level,
    )

    m = metrics(
        recon,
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
        " RMSE:",
        m["rmse"]
    )

    print(
        " MAE :",
        m["mae"]
    )

    print(
        " BIAS:",
        m["bias"]
    )

    print(
        " CORR:",
        m["corr"]
    )

    rows.append(
        {
            "variable": name,
            **m,
        }
    )

# =====================================================
# SAVE TABLE
# =====================================================

df = pd.DataFrame(
    rows
)

csv_file = (
    OUTDIR /
    "encoder_decoder_product_parity.csv"
)

df.to_csv(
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
