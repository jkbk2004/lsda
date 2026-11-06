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

CYCLE = "2026-08-11 00Z"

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

FIELDS = [

    ("T2M", None),
    ("D2M", None),
    ("MSLMA", None),
    ("CAPE", None),

    ("TMP", 900),
    ("TMP", 850),
    ("TMP", 700),
    ("TMP", 500),

    ("SPFH", 900),
    ("SPFH", 850),
    ("SPFH", 700),
    ("SPFH", 500),
]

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


def compute_metrics(bg, an):

    diff = an - bg

    rmse = np.sqrt(
        np.nanmean(
            diff ** 2
        )
    )

    mae = np.nanmean(
        np.abs(diff)
    )

    bias = np.nanmean(diff)

    return rmse, mae, bias


def plot_field(
    lon,
    lat,
    bg,
    an,
    variable,
    level,
    orog,
):

    increment = an - bg

    rmse, mae, bias = compute_metrics(
        bg,
        an,
    )

    title = (
        variable
        if level is None
        else f"{variable} {level} hPa"
    )

    vmin = min(
        np.nanmin(bg),
        np.nanmin(an),
    )

    vmax = max(
        np.nanmax(bg),
        np.nanmax(an),
    )

    inc_lim = np.nanpercentile(
        np.abs(increment),
        99,
    )

    fig = plt.figure(
        figsize=(20, 8)
    )

    fig.suptitle(
        (
            "Mantari In-House LS-3DVar Forecast Impact\n"
            f"{title} | F03 Lead | Cycle: {CYCLE}"
        ),
        fontsize=22,
        fontweight="bold",
    )

    # =================================================
    # BACKGROUND
    # =================================================

    ax = fig.add_subplot(131)

    im = ax.pcolormesh(
        lon,
        lat,
        bg,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )

    if orog is not None:

        ax.contour(
            lon,
            lat,
            orog,
            colors="k",
            linewidths=0.3,
            alpha=0.4,
        )

    ax.set_title(
        f"Background Forecast (F03)"
    )

    plt.colorbar(
        im,
        ax=ax,
    )

    # =================================================
    # ANALYSIS
    # =================================================

    ax = fig.add_subplot(132)

    im = ax.pcolormesh(
        lon,
        lat,
        an,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
    )

    if orog is not None:

        ax.contour(
            lon,
            lat,
            orog,
            colors="k",
            linewidths=0.3,
            alpha=0.4,
        )

    ax.set_title(
        f"Analysis Forecast (F03)"
    )

    plt.colorbar(
        im,
        ax=ax,
    )

    # =================================================
    # DIFFERENCE
    # =================================================

    ax = fig.add_subplot(133)

    im = ax.pcolormesh(
        lon,
        lat,
        increment,
        shading="auto",
        cmap="RdBu_r",
        vmin=-inc_lim,
        vmax=inc_lim,
    )

    if orog is not None:

        ax.contour(
            lon,
            lat,
            orog,
            colors="k",
            linewidths=0.3,
            alpha=0.4,
        )

    ax.set_title(
        (
            "Forecast Difference\n"
            "(Analysis - Background)\n"
            f"RMSE={rmse:.3f}  "
            f"MAE={mae:.3f}  "
            f"BIAS={bias:.3f}"
        )
    )

    plt.colorbar(
        im,
        ax=ax,
    )

    plt.tight_layout()

    if level is None:

        outfile = (
            OUTPUT_DIR /
            f"{variable.lower()}_forecast_impact_f03.png"
        )

    else:

        outfile = (
            OUTPUT_DIR /
            f"{variable.lower()}_{level}_forecast_impact_f03.png"
        )

    plt.savefig(
        outfile,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close()

    print(
        "saved:",
        outfile,
    )


# =====================================================
# LOAD
# =====================================================

print()
print("=" * 80)
print("LOADING")
print("=" * 80)

ds_bg = xr.open_dataset(BACKGROUND)
ds_an = xr.open_dataset(ANALYSIS)

lat = np.asarray(
    ds_bg["latitude"]
)

lon = np.asarray(
    ds_bg["longitude"]
)

# =====================================================
# TERRAIN
# =====================================================

orog = None

for name in [
    "OROG",
    "HGTCC",
]:

    if name in ds_bg:

        try:

            orog = extract_field(
                ds_bg,
                name,
            )

            break

        except Exception:

            pass

# =====================================================
# LOOP
# =====================================================

for variable, level in FIELDS:

    try:

        print(
            f"Processing {variable} {level}"
        )

        bg = extract_field(
            ds_bg,
            variable,
            level,
        )

        an = extract_field(
            ds_an,
            variable,
            level,
        )

        plot_field(
            lon,
            lat,
            bg,
            an,
            variable,
            level,
            orog,
        )

    except Exception as e:

        print(
            f"SKIP {variable} {level}: {e}"
        )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
