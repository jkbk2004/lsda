#!/usr/bin/env python3

import yaml
import numpy as np
import tensorflow as tf
import xarray as xr

from keras.models import load_model

from mantari.common import TEST_CONFIG

from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF
from mantari.diffusion_runtime_tf import DiffusionRuntimeTF
from mantari.autoregressive_rollout_runtime_tf import (
    AutoRegressiveRolloutRuntimeTF,
)
from mantari.fcst_emulator import ForecastEmulator


def extract_field(ds, var):

    x = ds[var]

    if "lead_time" in x.dims:
        x = x.isel(lead_time=0)

    if "time" in x.dims:
        x = x.isel(time=0)

    return np.asarray(x)


def compute_rmse(a, b):

    return np.sqrt(
        np.mean(
            (a - b) ** 2
        )
    )


with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

ref_dir = cfg[
    "operational_reference_dir"
]

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

hrrr_input = hrrr["model_input"]
gfs_input = gfs["model_input"]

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

model = load_model(
    cfg["forecast_engine"]["model_path"],
    compile=False,
)

builder = InputBuilderTF()

diffusion_runtime = DiffusionRuntimeTF(
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
)

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

for lead in [1, 2, 3]:

    state = ForecastStateTF(
        state_from_hour=tf.convert_to_tensor(
            hrrr_input[..., :predicted_channels],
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
            hrrr_input[..., predicted_channels:],
            dtype=tf.float32,
        ),
    )

    runtime = (
        AutoRegressiveRolloutRuntimeTF(
            model=model,
            input_builder=builder,
            diffusion_runtime=diffusion_runtime,
        )
    )

    forecast = runtime.rollout(
        state,
        lead,
        member=0,
    )

    ds_pred = emulator.run(
        forecast.numpy()
    )

    ds_ref = xr.open_dataset(
        f"{ref_dir}/hrrrcast_m00_f{lead:02d}.nc"
    )
    
    thresholds = {
        "T2M":   1e-4,
        "D2M":   1e-4,
        "MSLMA": 1e-3,
        "CAPE":  1e-1,
    }

    for field in [
            "T2M",
            "D2M",
            "MSLMA",
            "CAPE",
            ]:

        rmse = compute_rmse(
            extract_field(ds_pred, field),
            extract_field(ds_ref, field),
        )

        threshold = thresholds[field]

        print(
            lead,
            field,
            "RMSE=",
            rmse,
            "THRESH=",
            threshold,
        )

        assert rmse < threshold, (
            f"{field} RMSE={rmse:.6f} "
            f"threshold={threshold:.6f}"
        )

print("PASS")
