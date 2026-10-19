#!/usr/bin/env python3

import yaml
import numpy as np

from mantari.common import TEST_CONFIG
from mantari.fcst_emulator import ForecastEmulator


# --------------------------------------------------
# Metrics
# --------------------------------------------------

def field_metrics(a, b):

    diff = a - b

    rmse = np.sqrt(
        np.mean(diff ** 2)
    )

    mae = np.mean(
        np.abs(diff)
    )

    maxabs = np.max(
        np.abs(diff)
    )

    return rmse, mae, maxabs


def extract(ds, name):

    x = ds[name]

    if "lead_time" in x.dims:
        x = x.isel(lead_time=0)

    if "time" in x.dims:
        x = x.isel(time=0)

    return np.asarray(x)


# --------------------------------------------------
# Config
# --------------------------------------------------

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# --------------------------------------------------
# Emulator
# --------------------------------------------------

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

# --------------------------------------------------
# Load forecasts
# --------------------------------------------------

mantari = np.load(
    "mantari_forecast_f01.npy"
)

operational = np.load(
    "operational_forecast_f01.npy"
)

print()
print("=" * 80)
print("FORECAST TENSOR PARITY")
print("=" * 80)

tensor_diff = mantari - operational

print(
    "RMSE =",
    np.sqrt(
        np.mean(tensor_diff ** 2)
    )
)

print(
    "MAXABS =",
    np.max(
        np.abs(tensor_diff)
    )
)

# --------------------------------------------------
# Through emulator
# --------------------------------------------------

print()
print("=" * 80)
print("RUNNING EMULATOR")
print("=" * 80)

ds_mantari = emulator.run(
    mantari
)

ds_oper = emulator.run(
    operational
)

# --------------------------------------------------
# Compare fields
# --------------------------------------------------

fields = [

    "T2M",
    "D2M",
    "R2M",
    "PWAT",
    "MSLMA",
    "REFC",
    "CAPE",
    "CIN",

]

print()
print("=" * 80)
print("FIELD PARITY")
print("=" * 80)

for field in fields:

    if (
        field not in ds_mantari
        or field not in ds_oper
    ):
        continue

    a = extract(
        ds_mantari,
        field,
    )

    b = extract(
        ds_oper,
        field,
    )

    rmse, mae, maxabs = (
        field_metrics(
            a,
            b,
        )
    )

    print(
        f"{field:10s}"
        f" RMSE={rmse:12.6f}"
        f" MAE={mae:12.6f}"
        f" MAX={maxabs:12.6f}"
    )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
