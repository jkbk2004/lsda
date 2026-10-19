#!/usr/bin/env python3

import yaml
import numpy as np
import tensorflow as tf

from keras.models import load_model

from mantari.common import TEST_CONFIG

from mantari.forecast_state_tf import ForecastStateTF
from mantari.input_builder_tf import InputBuilderTF
from mantari.diffusion_runtime_tf import DiffusionRuntimeTF
from mantari.autoregressive_rollout_runtime_tf import (
    AutoRegressiveRolloutRuntimeTF,
)

# =====================================================
# Config
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# =====================================================
# Load data
# =====================================================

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

# =====================================================
# State factory
# =====================================================

def create_state():

    return ForecastStateTF(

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

# =====================================================
# Model
# =====================================================

print()
print("Loading model ...")

model = load_model(
    cfg["forecast_engine"]["model_path"],
    compile=False,
)

print("Model loaded")

# =====================================================
# Runtime objects
# =====================================================

builder = InputBuilderTF()

diffusion_runtime = DiffusionRuntimeTF(
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
)

rollout_runtime = (
    AutoRegressiveRolloutRuntimeTF(
        model=model,
        input_builder=builder,
        diffusion_runtime=diffusion_runtime,
    )
)

# =====================================================
# Compare
# =====================================================

for hour in [1, 2, 3]:

    print()
    print("#" * 80)
    print(f"HOUR {hour}")
    print("#" * 80)

    #
    # Direct diffusion path
    #
    direct_state = create_state()

    X = builder.build_input(
        direct_state,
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

    direct_fcst = diffusion_runtime.predict(
        model=model,
        X=X,
        anchor_noise=anchor_noise,
        member=0,
        hour=hour,
    )

    direct_fcst = direct_fcst.numpy()

    #
    # Rollout path
    #
    rollout_state = create_state()

    rollout_fcst = rollout_runtime.rollout(
        state=rollout_state,
        lead_hours=hour,
        member=0,
    )

    rollout_fcst = rollout_fcst.numpy()

    #
    # Save
    #
    np.save(
        f"direct_fcst_f{hour:02d}.npy",
        direct_fcst,
    )

    np.save(
        f"rollout_fcst_f{hour:02d}.npy",
        rollout_fcst,
    )

    #
    # Compare
    #
    diff = rollout_fcst - direct_fcst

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

    print(
        "RMSE   =",
        rmse,
    )

    print(
        "MAE    =",
        mae,
    )

    print(
        "MAXABS =",
        maxabs,
    )

    errs = []

    for c in range(
        direct_fcst.shape[-1]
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
    print("TOP 20 CHANNEL ERRORS")

    for err, c in errs[:20]:

        print(
            f"{c:3d} {err:.8f}"
        )

print()
print("=" * 80)
print("DONE")
print("=" * 80)
