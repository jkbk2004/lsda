#!/usr/bin/env python3

from pathlib import Path
import sys

import yaml
import numpy as np
import pandas as pd
import tensorflow as tf
import xarray as xr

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
            np.nanmean(
                diff ** 2
            )
        )
    )

    mae = float(
        np.nanmean(
            np.abs(diff)
        )
    )

    bias = float(
        np.nanmean(
            diff
        )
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

print()
print(
    "input shape:",
    X.shape,
)

# =====================================================
# MODEL OUTPUT
# =====================================================

print()
print("=" * 80)
print("RUN MODEL")
print("=" * 80)

forecast = model(
    X,
    training=False,
).numpy()

print(
    "forecast shape:",
    forecast.shape,
)

# =====================================================
# EMULATOR
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_model = emulator.run(
    forecast
)

outfile = (
    OUTDIR /
    "model_output_product.nc"
)

ds_model.to_netcdf(outfile)

print()
print("saved:", outfile)

# =====================================================
# VARIABLES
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

# =====================================================
# ALL LEADS
# =====================================================

all_rows = []

for lead in [0, 1, 2, 3]:

    ref_file = (
        reference_dir /
        f"hrrrcast_m00_f{lead:02d}.nc"
    )

    if not ref_file.exists():

        print()
        print(
            "missing:",
            ref_file,
        )

        continue

    ds_ref = xr.open_dataset(
        ref_file
    )

    print()
    print("=" * 80)
    print(
        f"COMPARISON TO F{lead:02d}"
    )
    print("=" * 80)

    for variable, level in FIELDS:

        if variable not in ds_ref:
            continue

        if variable not in ds_model:
            continue

        ref = extract_field(
            ds_ref,
            variable,
            level,
        )

        pred = extract_field(
            ds_model,
            variable,
            level,
        )

        m = metrics(
            pred,
            ref,
        )

        if level is None:
            name = variable
        else:
            name = f"{variable}{level}"

        print(
            f"{name:10s} "
            f"rmse={m['rmse']:10.4f} "
            f"mae={m['mae']:10.4f} "
            f"bias={m['bias']:10.4f} "
            f"corr={m['corr']:8.4f}"
        )

        all_rows.append(
            {
                "lead": lead,
                "variable": name,
                "rmse": m["rmse"],
                "mae": m["mae"],
                "bias": m["bias"],
                "corr": m["corr"],
            }
        )        

# =====================================================
# SAVE RESULTS
# =====================================================

df = pd.DataFrame(
    all_rows
)

csv_file = (
    OUTDIR /
    "model_vs_operational_product.csv"
)

df.to_csv(
    csv_file,
    index=False,
)

print()
print("saved:", csv_file)

# =====================================================
# BEST MATCH SUMMARY
# =====================================================

print()
print("=" * 80)
print("BEST MATCHES")
print("=" * 80)

for variable in sorted(
    df["variable"].unique()
):

    subset = df[
        df["variable"] == variable
    ]

    best = subset.loc[
        subset["rmse"].idxmin()
    ]

    print(
        f"{variable:10s} "
        f"best=F{int(best['lead']):02d} "
        f"rmse={best['rmse']:.4f} "
        f"corr={best['corr']:.4f}"
    )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
