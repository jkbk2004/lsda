#!/usr/bin/env python3

from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import xarray as xr

from mantari.common import TEST_CONFIG

# ==================================================
# Config
# ==================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

OUTPUT_DIR = Path(
    cfg["outputs"]["directory"]
)

BACKGROUND_FILE = (
    OUTPUT_DIR /
    "background_forecast.nc"
)

ANALYSIS_FILE = (
    OUTPUT_DIR /
    "analysis_forecast.nc"
)

OBS_FILE = (
    OUTPUT_DIR /
    "observations.csv"
)

# ==================================================
# Helpers
# ==================================================

def rmse(obs, model):

    return np.sqrt(
        np.mean(
            (model - obs) ** 2
        )
    )

def mae(obs, model):

    return np.mean(
        np.abs(
            model - obs
        )
    )

def bias(obs, model):

    return np.mean(
        model - obs
    )

# ==================================================
# Load
# ==================================================

print()
print("=" * 80)
print("LOADING FILES")
print("=" * 80)

ds_b = xr.open_dataset(
    BACKGROUND_FILE
)

ds_a = xr.open_dataset(
    ANALYSIS_FILE
)

obs_df = pd.read_csv(
    OBS_FILE
)

print(
    "background:",
    BACKGROUND_FILE
)

print(
    "analysis:",
    ANALYSIS_FILE
)

print(
    "observations:",
    OBS_FILE
)

print()

print(
    "n obs:",
    len(obs_df)
)

# ==================================================
# Verification
# ==================================================

obs_vals = []
bg_vals = []
an_vals = []

for _, row in obs_df.iterrows():

    iy = int(
        row["iy"]
    )

    ix = int(
        row["ix"]
    )

    obs = float(
        row["value"]
    )

    bg = float(
        ds_b["T2M"].isel(
            lead_time=0,
            time=0,
            latitude=iy,
            longitude=ix,
        )
    )

    an = float(
        ds_a["T2M"].isel(
            lead_time=0,
            time=0,
            latitude=iy,
            longitude=ix,
        )
    )

    obs_vals.append(obs)
    bg_vals.append(bg)
    an_vals.append(an)

obs_vals = np.asarray(obs_vals)

bg_vals = np.asarray(bg_vals)

an_vals = np.asarray(an_vals)

# ==================================================
# Statistics
# ==================================================

bg_rmse = rmse(
    obs_vals,
    bg_vals,
)

an_rmse = rmse(
    obs_vals,
    an_vals,
)

bg_mae = mae(
    obs_vals,
    bg_vals,
)

an_mae = mae(
    obs_vals,
    an_vals,
)

bg_bias = bias(
    obs_vals,
    bg_vals,
)

an_bias = bias(
    obs_vals,
    an_vals,
)

improvement = (
    100.0
    * (
        bg_rmse
        - an_rmse
    )
    / bg_rmse
)

# ==================================================
# Report
# ==================================================

print()
print("=" * 80)
print("T2M FORECAST IMPACT")
print("=" * 80)

print()

print(
    f"Background RMSE : {bg_rmse:.3f}"
)

print(
    f"Analysis RMSE   : {an_rmse:.3f}"
)

print(
    f"Improvement     : {improvement:.2f}%"
)

print()

print(
    f"Background MAE  : {bg_mae:.3f}"
)

print(
    f"Analysis MAE    : {an_mae:.3f}"
)

print()

print(
    f"Background BIAS : {bg_bias:.3f}"
)

print(
    f"Analysis BIAS   : {an_bias:.3f}"
)

# ==================================================
# Save diagnostics
# ==================================================

diag = pd.DataFrame(
    {
        "obs": obs_vals,
        "background": bg_vals,
        "analysis": an_vals,
        "background_innovation":
            bg_vals - obs_vals,
        "analysis_innovation":
            an_vals - obs_vals,
    }
)

diag.to_csv(
    OUTPUT_DIR /
    "forecast_impact_diagnostics.csv",
    index=False,
)

print()

print(
    "saved:",
    OUTPUT_DIR /
    "forecast_impact_diagnostics.csv"
)

# ==================================================
# Assertion
# ==================================================

assert an_rmse < bg_rmse, (
    f"Analysis RMSE ({an_rmse}) "
    f"must improve "
    f"Background RMSE ({bg_rmse})"
)

print()
print("=" * 80)
print("PASS")
print("=" * 80)
