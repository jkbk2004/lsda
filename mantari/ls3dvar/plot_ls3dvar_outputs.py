#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import xarray as xr

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# =====================================================
# SETTINGS
# =====================================================

VARIABLE = "TMP"

LEVEL = 850
# LEVEL = None for surface fields

REFERENCE = (
    "/home/jonggyunkim/runs/s3/HRRRCast-live/"
    "subrun.ref/20260811/00/"
    "hrrrcast_m00_f03.nc"
)

OUTPUT_DIR = Path(
    "./output/test_20260811_00"
)

BACKGROUND = (
    OUTPUT_DIR /
    "background_forecast_f03.nc"
)

ANALYSIS = (
    OUTPUT_DIR /
    "analysis_forecast_f03.nc"
)

# =====================================================
# HELPERS
# =====================================================

def extract_field(
    ds,
    variable,
    level=None,
):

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

    return np.asarray(
        x
    ).squeeze()


def compute_metrics(
    a,
    b,
):

    diff = a - b

    rmse = np.sqrt(
        np.nanmean(
            diff ** 2
        )
    )

    mae = np.nanmean(
        np.abs(diff)
    )

    bias = np.nanmean(
        diff
    )

    corr = np.corrcoef(
        a.ravel(),
        b.ravel(),
    )[0, 1]

    return (
        rmse,
        mae,
        bias,
        corr,
    )

# =====================================================
# LOAD
# =====================================================

print()
print("=" * 80)
print("LOADING FILES")
print("=" * 80)

ds_ref = xr.open_dataset(
    REFERENCE
)

ds_bg = xr.open_dataset(
    BACKGROUND
)

ds_an = xr.open_dataset(
    ANALYSIS
)

# =====================================================
# EXTRACT
# =====================================================

op = extract_field(
    ds_ref,
    VARIABLE,
    LEVEL,
)

bg = extract_field(
    ds_bg,
    VARIABLE,
    LEVEL,
)

an = extract_field(
    ds_an,
    VARIABLE,
    LEVEL,
)

increment = an - bg

bg_error = bg - op

an_error = an - op

error_reduction = (
    np.abs(bg_error)
    -
    np.abs(an_error)
)

# =====================================================
# METRICS
# =====================================================

bg_rmse, bg_mae, bg_bias, bg_corr = (
    compute_metrics(
        bg,
        op,
    )
)

an_rmse, an_mae, an_bias, an_corr = (
    compute_metrics(
        an,
        op,
    )
)

print()
print("=" * 80)
print(f"{VARIABLE} {LEVEL}")
print("=" * 80)

print()

print(
    "Background RMSE:",
    bg_rmse,
)

print(
    "Analysis RMSE:",
    an_rmse,
)

print()

print(
    "Background MAE:",
    bg_mae,
)

print(
    "Analysis MAE:",
    an_mae,
)

print()

print(
    "Background Bias:",
    bg_bias,
)

print(
    "Analysis Bias:",
    an_bias,
)

print()

print(
    "Background Corr:",
    bg_corr,
)

print(
    "Analysis Corr:",
    an_corr,
)

if bg_rmse > 0:

    print()

    print(
        "Improvement (%):",
        100.0
        * (bg_rmse - an_rmse)
        / bg_rmse,
    )

# =====================================================
# PLOT RANGES
# =====================================================

vmin = min(
    np.nanmin(op),
    np.nanmin(bg),
    np.nanmin(an),
)

vmax = max(
    np.nanmax(op),
    np.nanmax(bg),
    np.nanmax(an),
)

inc_max = np.nanmax(
    np.abs(increment)
)

err_max = np.nanmax(
    np.abs(error_reduction)
)

# =====================================================
# FIGURE
# =====================================================

fig = plt.figure(
    figsize=(20, 14)
)

#
# Operational
#
ax = fig.add_subplot(231)

im = ax.imshow(
    op,
    origin="lower",
    cmap="turbo",
    vmin=vmin,
    vmax=vmax,
)

ax.set_title(
    f"Operational {VARIABLE}"
)

plt.colorbar(
    im,
    ax=ax,
)

#
# Background
#
ax = fig.add_subplot(232)

im = ax.imshow(
    bg,
    origin="lower",
    cmap="turbo",
    vmin=vmin,
    vmax=vmax,
)

ax.set_title(
    "Background"
)

plt.colorbar(
    im,
    ax=ax,
)

#
# Analysis
#
ax = fig.add_subplot(233)

im = ax.imshow(
    an,
    origin="lower",
    cmap="turbo",
    vmin=vmin,
    vmax=vmax,
)

ax.set_title(
    "Analysis"
)

plt.colorbar(
    im,
    ax=ax,
)

#
# Increment
#
ax = fig.add_subplot(234)

im = ax.imshow(
    increment,
    origin="lower",
    cmap="RdBu_r",
    vmin=-inc_max,
    vmax=inc_max,
)

ax.set_title(
    "Analysis - Background"
)

plt.colorbar(
    im,
    ax=ax,
)

#
# Background Error
#
ax = fig.add_subplot(235)

im = ax.imshow(
    bg_error,
    origin="lower",
    cmap="RdBu_r",
)

ax.set_title(
    "Background Error"
)

plt.colorbar(
    im,
    ax=ax,
)

#
# Error Reduction
#
ax = fig.add_subplot(236)

im = ax.imshow(
    error_reduction,
    origin="lower",
    cmap="RdBu",
    vmin=-err_max,
    vmax=err_max,
)

ax.set_title(
    "Error Reduction"
)

plt.colorbar(
    im,
    ax=ax,
)

plt.tight_layout()

if LEVEL is None:

    outfile = (
        OUTPUT_DIR /
        f"{VARIABLE.lower()}_ls3dvar.png"
    )

else:

    outfile = (
        OUTPUT_DIR /
        f"{VARIABLE.lower()}_{LEVEL}_ls3dvar.png"
    )

plt.savefig(
    outfile,
    dpi=200,
    bbox_inches="tight",
)

plt.close()

print()
print(
    "saved:",
    outfile,
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
