#!/usr/bin/env python3

"""
Real LS3DVAR operational validation.

Background forecast:
    latent_background
        ->
    rollout
        ->
    forecast

Analysis forecast:
    latent_analysis
        ->
    rollout
        ->
    forecast

Verification:
    station observations
"""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from keras.models import load_model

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

from mantari.autoregressive_rollout_runtime_tf import (
    AutoRegressiveRolloutRuntimeTF,
)

from mantari.fcst_emulator import (
    ForecastEmulator,
)

# ==================================================
# CONFIG
# ==================================================

LEADS = [1, 2, 3]

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

#
OUTPUT_DIR = Path(
    cfg["outputs"]["directory"]
)

OBS_FILE = (
    OUTPUT_DIR
    / "observations.csv"
)

LATENT_BACKGROUND = (
    OUTPUT_DIR
    / "latent_background.npy"
)

LATENT_ANALYSIS = (
    OUTPUT_DIR
    / "latent_analysis.npy"
)
#

# ==================================================
# HELPERS
# ==================================================

def station_rmse(obs, model):

    diff = model - obs

    return np.sqrt(
        np.mean(diff ** 2)
    )


def create_state(
    hrrr_input,
    gfs_input,
    init_datetime,
    predicted_channels,
    gfs_channels,
    static_channels,
):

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
            init_datetime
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

# ==================================================
# LOAD NPZ
# ==================================================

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

# ==================================================
# LOAD MODEL
# ==================================================

print()
print("=" * 80)
print("LOADING MODEL")
print("=" * 80)

model = load_model(
    cfg["forecast_engine"]["model_path"],
    compile=False,
)

# ==================================================
# LOAD LS3DVAR PRODUCTS
# ==================================================

latent_b = np.load(
    LATENT_BACKGROUND
)

latent_a = np.load(
    LATENT_ANALYSIS
)

obs_df = pd.read_csv(
    OBS_FILE
)

# ==================================================
# RUNTIME
# ==================================================

builder = InputBuilderTF()

diffusion_runtime = DiffusionRuntimeTF(
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
)

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

# ==================================================
# BACKGROUND
# ==================================================

background_results = {}

for lead in LEADS:

    rollout_runtime = (
        AutoRegressiveRolloutRuntimeTF(
            model=model,
            input_builder=builder,
            diffusion_runtime=diffusion_runtime,
        )
    )

    forecast_state = create_state(
        hrrr_input,
        gfs_input,
        hrrr["init_datetime"],
        predicted_channels,
        gfs_channels,
        static_channels,
    )

    #
    # inject latent background
    #
    forecast_state.state_from_hour = (
        tf.convert_to_tensor(
            latent_b,
            dtype=tf.float32,
        )
    )

    forecast_b = rollout_runtime.rollout(
        state=forecast_state,
        lead_hours=lead,
        member=0,
    )

    ds_b = emulator.run(
        forecast_b.numpy()
    )

    background_results[
        lead
    ] = ds_b

# ==================================================
# ANALYSIS
# ==================================================

analysis_results = {}

for lead in LEADS:

    rollout_runtime = (
        AutoRegressiveRolloutRuntimeTF(
            model=model,
            input_builder=builder,
            diffusion_runtime=diffusion_runtime,
        )
    )

    forecast_state = create_state(
        hrrr_input,
        gfs_input,
        hrrr["init_datetime"],
        predicted_channels,
        gfs_channels,
        static_channels,
    )

    #
    # inject latent analysis
    #
    forecast_state.state_from_hour = (
        tf.convert_to_tensor(
            latent_a,
            dtype=tf.float32,
        )
    )

    forecast_a = rollout_runtime.rollout(
        state=forecast_state,
        lead_hours=lead,
        member=0,
    )

    ds_a = emulator.run(
        forecast_a.numpy()
    )

    analysis_results[
        lead
    ] = ds_a

# ==================================================
# VERIFY
# ==================================================

print()
print("=" * 80)
print("LS3DVAR FORECAST IMPACT")
print("=" * 80)

for lead in LEADS:

    print()
    print(
        f"Lead = F{lead:02d}"
    )

    ds_b = background_results[
        lead
    ]

    ds_a = analysis_results[
        lead
    ]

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

    bg_rmse = station_rmse(
        obs_vals,
        bg_vals,
    )

    an_rmse = station_rmse(
        obs_vals,
        an_vals,
    )

    print(
        f"Background RMSE : {bg_rmse:.3f}"
    )

    print(
        f"Analysis RMSE   : {an_rmse:.3f}"
    )

    improvement = (
        100.0
        * (bg_rmse - an_rmse)
        / bg_rmse
    )

    print(
        f"Improvement     : {improvement:.2f}%"
    )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
