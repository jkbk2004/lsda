#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import tensorflow as tf
import xarray as xr
import yaml

from mantari.common import TEST_CONFIG

from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF
from mantari.diffusion_runtime_tf import DiffusionRuntimeTF
from mantari.autoregressive_rollout_runtime_tf import (
    AutoRegressiveRolloutRuntimeTF,
)

from mantari.fcst_emulator import ForecastEmulator

# --------------------------------------------------
# HRRRCast model
# --------------------------------------------------

import sys

HRRRCAST_SRC = (
    Path(__file__).resolve().parents[2] / "src"
)

sys.path.insert(0, str(HRRRCAST_SRC))

import fcst
from utils import setup_logging

print()
print("=" * 80)
print("FCST FILE")
print("=" * 80)
print(fcst.__file__)

fcst.logger = setup_logging("INFO")

from fcst import ForecastModel

def create_state():

    return ForecastStateTF(

        state_from_hour=tf.convert_to_tensor(
            hrrr_input[
                ...,
                :predicted_channels
            ],
            dtype=tf.float32,
        ),

        forcing_input=tf.convert_to_tensor(
            gfs_input,
            dtype=tf.float32,
        ),

        init_datetime=str(
            hrrr["init_datetime"]
        ),

        predicted_channels=predicted_channels,
        gfs_channels=gfs_channels,
        static_channels=static_channels,

        static_fields=tf.convert_to_tensor(
            hrrr_input[
                ...,
                predicted_channels:
            ],
            dtype=tf.float32,
        ),
    )

# --------------------------------------------------
# Metrics
# --------------------------------------------------

def extract_field(ds, var):

    x = ds[var]

    if "lead_time" in x.dims:
        x = x.isel(lead_time=0)

    if "time" in x.dims:
        x = x.isel(time=0)

    return np.asarray(x).squeeze()


def compute_metrics(test, ref):

    diff = test - ref

    rmse = np.sqrt(
        np.nanmean(diff ** 2)
    )

    mae = np.nanmean(
        np.abs(diff)
    )

    bias = np.nanmean(diff)

    corr = np.corrcoef(
        test.ravel(),
        ref.ravel(),
    )[0, 1]

    return rmse, mae, bias, corr

# --------------------------------------------------
# Stats
# --------------------------------------------------

def compute_stats(test, ref):

    diff = test - ref

    rmse = np.sqrt(
        np.nanmean(diff ** 2)
    )

    mae = np.nanmean(
        np.abs(diff)
    )

    bias = np.nanmean(diff)

    corr = np.corrcoef(
        test.ravel(),
        ref.ravel(),
    )[0, 1]

    return rmse, mae, bias, corr


# --------------------------------------------------
# Config
# --------------------------------------------------

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

reference_dir = Path(
    cfg["operational_reference_dir"]
)

# --------------------------------------------------
# Inputs
# --------------------------------------------------

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

hrrr_input = hrrr["model_input"]

import numpy as np

tail = hrrr_input[0, 0, 0, 318:329]

np.set_printoptions(
    suppress=False,
    precision=8,
)

print("TAIL=", tail)

gfs_input = gfs["model_input"]

print("hrrr_input shape =", hrrr_input.shape)
print("gfs_input shape  =", gfs_input.shape)

print()
print("=" * 80)
print("FORCING ARRAY")
print("=" * 80)

print(
    "shape:",
    gfs_input.shape,
)

for i in range(3):

    print()

    print(
        f"GFS HOUR INDEX {i}"
    )

    print(
        gfs_input[
            i,
            0,
            0,
            :10
        ]
    )

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

gfs_channels = gfs_input.shape[-1]

static_channels = (
    hrrr_input.shape[-1]
    - predicted_channels
)

# --------------------------------------------------
# State
# --------------------------------------------------

state = ForecastStateTF(

    state_from_hour=tf.convert_to_tensor(
        hrrr_input[
            ...,
            :predicted_channels
        ],
        dtype=tf.float32,
    ),

    forcing_input=tf.convert_to_tensor(
        gfs_input,
        dtype=tf.float32,
    ),

    init_datetime=str(
        hrrr["init_datetime"]
    ),

    predicted_channels=predicted_channels,

    gfs_channels=gfs_channels,

    static_channels=static_channels,

    static_fields=tf.convert_to_tensor(
        hrrr_input[
            ...,
            predicted_channels:
        ],
        dtype=tf.float32,
    ),
)

#

# --------------------------------------------------
# Model
# --------------------------------------------------

from keras.models import load_model

model = load_model(
    cfg["forecast_engine"]["model_path"],
    compile=False,
)

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

# --------------------------------------------------
# Runtime
# --------------------------------------------------

builder = InputBuilderTF()

diffusion_runtime = DiffusionRuntimeTF(
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
    diffusion_sampler="dpmpp-2m",
)

rollout_runtime = (
    AutoRegressiveRolloutRuntimeTF(
        model=model,
        input_builder=builder,
        diffusion_runtime=diffusion_runtime,
    )
)

#

# --------------------------------------------------
# Helpers
# --------------------------------------------------

from mantari.fcst_emulator import ForecastEmulator


def extract_field(ds, var):

    x = ds[var]

    if "lead_time" in x.dims:
        x = x.isel(lead_time=0)

    if "time" in x.dims:
        x = x.isel(time=0)

    return np.asarray(x).squeeze()


def compute_metrics(test, ref):

    diff = test - ref

    rmse = np.sqrt(
        np.nanmean(diff ** 2)
    )

    mae = np.nanmean(
        np.abs(diff)
    )

    bias = np.nanmean(diff)

    corr = np.corrcoef(
        test.ravel(),
        ref.ravel(),
    )[0, 1]

    return rmse, mae, bias, corr


# --------------------------------------------------
# Emulator
# --------------------------------------------------

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

# --------------------------------------------------
# Leads
# --------------------------------------------------

for lead in [1, 2, 3]:

    print()
    print("=" * 80)
    print(f"ROLLOUT F{lead:02d}")
    print("=" * 80)

    #
    # Fresh state
    #
    state = create_state()

    #
    # Fresh runtime
    #
    rollout_runtime = (
        AutoRegressiveRolloutRuntimeTF(
            model=model,
            input_builder=builder,
            diffusion_runtime=diffusion_runtime,
        )
    )

    #
    # Run rollout
    #
    y = rollout_runtime.rollout(
        state=state,
        lead_hours=lead,
        member=0,
    )

    pred = y.numpy()

    np.save(
        f"rollout_f{lead:02d}.npy",
        pred,
    )

    print(
        "rollout output shape:",
        pred.shape,
    )

    print(
        f"saved rollout_f{lead:02d}.npy"
    )

    #
    # Forecast emulator
    #
    ds_pred = emulator.run(
        pred
    )

    #
    # Operational reference
    #
    ref_file = (
        reference_dir
        / f"hrrrcast_m00_f{lead:02d}.nc"
    )

    if not ref_file.exists():

        print()
        print("WARNING: missing reference")
        print(ref_file)

        continue

    ds_ref = xr.open_dataset(
        ref_file
    )

    print()
    print("Reference variables:")

    print(
        list(ds_ref.data_vars)
    )

    #
    # Forecast summary
    #
    print()
    print(
        "Prediction min:",
        float(np.min(pred))
    )

    print(
        "Prediction max:",
        float(np.max(pred))
    )

    print(
        "Prediction mean:",
        float(np.mean(pred))
    )

    #
    # Surface field parity
    #
    print()
    print("-" * 80)
    print("FIELD PARITY")
    print("-" * 80)

    fields = [
        "T2M",
        "D2M",
        "MSLMA",
        "REFC",
        "CAPE",
    ]

    for field in fields:

        if (
            field not in ds_pred
            or field not in ds_ref
        ):
            continue

        try:

            test = extract_field(
                ds_pred,
                field,
            )

            ref = extract_field(
                ds_ref,
                field,
            )

            rmse, mae, bias, corr = (
                compute_metrics(
                    test,
                    ref,
                )
            )

            print(
                f"{field:10s}"
                f" RMSE={rmse:10.6f}"
                f" MAE={mae:10.6f}"
                f" BIAS={bias:10.6f}"
                f" CORR={corr:10.6f}"
            )

        except Exception as e:

            print(
                f"{field:10s} ERROR: {e}"
            )

    #
    # Upper-air parity
    #
    print()
    print("-" * 80)
    print("TMP LEVEL PARITY")
    print("-" * 80)

    for level in [850, 700, 500]:

        try:

            test = np.asarray(
              ds_pred["TMP"].sel(
                    level=level
                )
            )

            ref = np.asarray(
                ds_ref["TMP"].sel(
                    level=level
                )
            )

            rmse, mae, bias, corr = (
                compute_metrics(
                    test,
                    ref,
                )
            )

            print(
                f"TMP_{level:4d}"
                f" RMSE={rmse:10.6f}"
                f" MAE={mae:10.6f}"
                f" BIAS={bias:10.6f}"
                f" CORR={corr:10.6f}"
            )

        except Exception as e:

            print(
                f"TMP_{level:4d} ERROR: {e}"
            )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
