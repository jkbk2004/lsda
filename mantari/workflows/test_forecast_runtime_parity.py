#!/usr/bin/env python3

from pathlib import Path
import sys

import yaml
import numpy as np
import tensorflow as tf

# --------------------------------------------------
# HRRRCast
# --------------------------------------------------

HRRRCAST_SRC = (
    Path(__file__).resolve().parents[2] / "src"
)

sys.path.insert(
    0,
    str(HRRRCAST_SRC),
)

import fcst

from fcst import (
    WeatherForecaster,
    PreprocessedDataLoader,
)

from utils import setup_logging

fcst.logger = setup_logging("INFO")

# --------------------------------------------------
# Mantari
# --------------------------------------------------

from mantari.common import TEST_CONFIG

from mantari.forecast_state_tf import (
    ForecastStateTF,
)

from mantari.input_builder_tf import (
    InputBuilderTF,
)

from mantari.diffusion_runtime_tf import (
    DiffusionRuntimeTF,
)

# --------------------------------------------------
# Config
# --------------------------------------------------

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# --------------------------------------------------
# Load NPZs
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

print()
print("=" * 80)
print("METADATA")
print("=" * 80)

print(
    "predicted_channels =",
    predicted_channels,
)

print(
    "gfs_channels =",
    gfs_channels,
)

print(
    "static_channels =",
    static_channels,
)

# --------------------------------------------------
# State factory
# --------------------------------------------------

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
# Loaders
# --------------------------------------------------

loader_hrrr = PreprocessedDataLoader(
    cfg["hrrr_npz"]
)

loader_gfs = PreprocessedDataLoader(
    cfg["gfs_npz"]
)

# --------------------------------------------------
# Model
# --------------------------------------------------

print()
print("Loading model...")

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    compile=False,
)

print("Model loaded")

# --------------------------------------------------
# Runtime objects
# --------------------------------------------------

builder = InputBuilderTF()

runtime = DiffusionRuntimeTF(
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
)

weather = WeatherForecaster(
    loader_hrrr,
    loader_gfs,
    num_members=1,
    members=[0],
    batch_size=1,
    use_diffusion=True,
    lead_hours=3,
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
    static_channels=static_channels,
)

# --------------------------------------------------
# Compare
# --------------------------------------------------

for hour in [1, 2, 3]:

    print()
    print("#" * 80)
    print(f"HOUR {hour}")
    print("#" * 80)

    state = create_state()

    X = builder.build_input(
        state,
        hour,
    )

    anchor_noise = tf.random.stateless_normal(
        (
            1,
            X.shape[1],
            X.shape[2],
            predicted_channels,
        ),
        seed=[0, 0],
        dtype=tf.float32,
    )

    # ----------------------------------------------
    # Mantari forecast
    # ----------------------------------------------

    mantari_fcst = runtime.predict(
        model=model,
        X=X,
        anchor_noise=anchor_noise,
        member=0,
        hour=hour,
    )

    mantari_fcst = mantari_fcst.numpy()

    np.save(
        f"mantari_forecast_f{hour:02d}.npy",
        mantari_fcst,
    )

    print(
        "saved",
        f"mantari_forecast_f{hour:02d}.npy"
    )

    print(
        "mantari mean =",
        np.mean(mantari_fcst)
    )

    # ----------------------------------------------
    # Operational forecast
    # ----------------------------------------------

    operational_fcst = weather.predict(
        model,
        X.numpy(),
        members=[0],
        hour=hour,
    )

    operational_fcst = np.asarray(
        operational_fcst
    )

    np.save(
        f"operational_forecast_f{hour:02d}.npy",
        operational_fcst,
    )

    print(
        "saved",
        f"operational_forecast_f{hour:02d}.npy"
    )

    print(
        "operational mean =",
        np.mean(operational_fcst)
    )

    # ----------------------------------------------
    # Compare
    # ----------------------------------------------

    diff = (
        mantari_fcst
        - operational_fcst
    )

    rmse = np.sqrt(
        np.mean(diff ** 2)
    )

    mae = np.mean(
        np.abs(diff)
    )

    maxabs = np.max(
        np.abs(diff)
    )

    print()
    print("RMSE   =", rmse)
    print("MAE    =", mae)
    print("MAXABS =", maxabs)

    errs = []

    for c in range(
        mantari_fcst.shape[-1]
    ):

        err = np.max(
            np.abs(
                diff[..., c]
            )
        )

        errs.append(
            (err, c)
        )

    errs.sort(
        reverse=True
    )

    print()
    print("TOP 20 CHANNELS")

    for err, c in errs[:20]:

        print(
            f"{c:3d}  {err:.8f}"
        )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
