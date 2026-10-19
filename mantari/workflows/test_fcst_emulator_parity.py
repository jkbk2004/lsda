#!/usr/bin/env python3

from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import xarray as xr

from mantari.common import TEST_CONFIG
from mantari.fcst_emulator import ForecastEmulator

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
# FORECAST TENSOR
# =====================================================

#
# Use the tensor that passed parity
#
# Adjust filename if your rollout parity
# workflow saves a different tensor.
#

forecast_file = (
    OUTDIR /
    "forecast_background.npy"
)

forecast = np.load(
    forecast_file
)

print()
print("=" * 80)
print("FORECAST TENSOR")
print("=" * 80)

print(
    "shape:",
    forecast.shape
)

print(
    "mean:",
    float(np.mean(forecast))
)

print(
    "std:",
    float(np.std(forecast))
)

# =====================================================
# FORECAST EMULATOR
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

print()
print("=" * 80)
print("RUN EMULATOR")
print("=" * 80)

ds_emu = emulator.run(
    forecast
)

emu_file = (
    OUTDIR /
    "emulator_parity.nc"
)

ds_emu.to_netcdf(
    emu_file
)

print(
    "saved:",
    emu_file,
)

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
# COMPARE LEADS
# =====================================================

rows = []

for lead in [0, 1, 2, 3]:

    ref_file = (
        reference_dir /
        f"hrrrcast_m00_f{lead:02d}.nc"
    )

    if not ref_file.exists():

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
        f"COMPARE TO F{lead:02d}"
    )
    print("=" * 80)

    for variable, level in FIELDS:

        if variable not in ds_ref:
            continue

        if variable not in ds_emu:
            continue

        truth = extract_field(
            ds_ref,
            variable,
            level,
        )

        pred = extract_field(
            ds_emu,
            variable,
            level,
        )

        m = metrics(
            pred,
            truth,
        )

        if level is None:
            name = variable
        else:
            name = f"{variable}{level}"

        print(
            f"{name:10s} "
            f"rmse={m['rmse']:10.4f} "
            f"corr={m['corr']:8.4f}"
        )

        rows.append(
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
# SAVE CSV
# =====================================================

df = pd.DataFrame(
    rows
)

csv_file = (
    OUTDIR /
    "fcst_emulator_parity.csv"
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

# =====================================================
# BEST MATCH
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
        f"corr={best['corr']:.4f}")

print()
print("=" * 80)
print("DONE")
print("=" * 80)
