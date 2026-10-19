#!/usr/bin/env python3

from pathlib import Path
import tempfile
import shutil

import numpy as np
import xarray as xr
import yaml

from mantari.common import *
from mantari.forecast_engine import ForecastEngine
from mantari.forecast_cycle import ForecastCycle

# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

REFERENCE_DIR = Path(
    cfg["operational_reference_dir"]
)

FIELDS = [
    "T2M",
    "D2M",
    "MSLMA",
    "REFC",
    "CAPE",
]

TMP_LEVELS = [
    850,
    700,
    500,
]

# =====================================================
# HELPERS
# =====================================================

def extract(ds, var, level=None):

    x = ds[var]

    if "lead_time" in x.dims:
        x = x.isel(lead_time=0)

    if "time" in x.dims:
        x = x.isel(time=0)

    if level is not None and "level" in x.dims:
        x = x.sel(level=level)

    return np.asarray(x).squeeze()


def compute_stats(test, ref):

    diff = test - ref

    rmse = np.sqrt(
        np.nanmean(
            diff ** 2
        )
    )

    bias = np.nanmean(
        diff
    )

    corr = np.corrcoef(
        test.ravel(),
        ref.ravel(),
    )[0, 1]

    return rmse, bias, corr


# =====================================================
# DETERMINE INIT TIME
# =====================================================

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

init_time = str(
    hrrr["init_datetime"]
)

print()
print("=" * 80)
print("AUTOREGRESSIVE REPRODUCTION TEST")
print("=" * 80)

print()
print(
    "Init time:",
    init_time
)

# =====================================================
# TEMP OUTPUT DIRECTORY
# =====================================================

tmpdir = Path(
    tempfile.mkdtemp(
        prefix="autoreg_repro_"
    )
)

print()
print(
    "Temporary output:"
)

print(
    tmpdir
)

# =====================================================
# RUN OPERATIONAL FORECAST PATH
# =====================================================

cycle = ForecastCycle(
    cfg
)

cycle.summary()

base_dir = Path(
    cfg["hrrr_npz"]
).parents[2]

cycle.run(
    init_time=init_time,
    base_dir=base_dir,
    output_dir=tmpdir,
)

# =====================================================
# LOCATE GENERATED FILES
# =====================================================

generated = sorted(
    tmpdir.rglob(
        "hrrrcast_m00_f*.nc"
    )
)

print()
print("Generated files:")

for f in generated:
    print(" ", f)

# =====================================================
# COMPARE AGAINST REFERENCE
# =====================================================

print()
print("=" * 80)
print("FIELD COMPARISON")
print("=" * 80)

for lead in [1, 2, 3]:

    test_file = None

    for f in generated:

        if f.name.endswith(
            f"f{lead:02d}.nc"
        ):
            test_file = f
            break

    if test_file is None:

        print()
        print(
            f"F{lead:02d} missing"
        )

        continue

    ref_file = (
        REFERENCE_DIR
        /
        f"hrrrcast_m00_f{lead:02d}.nc"
    )

    ds_test = xr.open_dataset(
        test_file
    )

    ds_ref = xr.open_dataset(
        ref_file
    )

    print()
    print("=" * 60)
    print(
        f"F{lead:02d}"
    )
    print("=" * 60)

    #
    # Surface fields
    #

    for field in FIELDS:

        if (
            field not in ds_ref
            or field not in ds_test
        ):
            continue

        test = extract(
            ds_test,
            field,
        )

        ref = extract(
            ds_ref,
            field,
        )

        rmse, bias, corr = compute_stats(
            test,
            ref,
        )

        print(
            f"{field:10s}"
            f" RMSE={rmse:10.6f}"
            f" BIAS={bias:10.6f}"
            f" CORR={corr:10.6f}"
        )

    #
    # Upper-air temp
    #

    for level in TMP_LEVELS:

        test = extract(
            ds_test,
            "TMP",
            level=level,
        )

        ref = extract(
            ds_ref,
            "TMP",
            level=level,
        )

        rmse, bias, corr = compute_stats(
            test,
            ref,
        )

        print(
            f"TMP_{level:4d}"
            f" RMSE={rmse:10.6f}"
            f" BIAS={bias:10.6f}"
            f" CORR={corr:10.6f}"
        )

# =====================================================
# CLEANUP
# =====================================================

print()
print("=" * 80)
print("DONE")
print("=" * 80)

print()
print(
   "Temporary output retained:"
)

print(
    tmpdir
)
