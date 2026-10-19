#!/usr/bin/env python3

from pathlib import Path
import sys
import logging

import numpy as np
import tensorflow as tf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

import resnet

from mantari.common import TEST_CONFIG

from mantari.ls3dvar.input_builder import (
    build_operational_input,
)

import src.fcst as fcst

from src.fcst import (
    WeatherForecaster,
    PreprocessedDataLoader,
)

# =====================================================
# LOGGER
# =====================================================

fcst.logger = logging.getLogger("x_model_trace")

if not fcst.logger.handlers:
    fcst.logger.addHandler(
        logging.StreamHandler()
    )

fcst.logger.setLevel(logging.INFO)

# =====================================================
# CUSTOM OBJECTS
# =====================================================

CUSTOM_OBJECTS = {
    "CastLayer": resnet.CastLayer,
    "ChannelPoolAvg": resnet.ChannelPoolAvg,
    "ChannelSliceLayer": resnet.ChannelSliceLayer,
    "OutputMaskLayer": resnet.OutputMaskLayer,
    "RecomputeSubModel": resnet.RecomputeSubModel,
    "ReflectPadLayer": resnet.ReflectPadLayer,
    "SpatialGroupedLayer": resnet.SpatialGroupedLayer,
    "TimeCondLayer": resnet.TimeCondLayer,
    "UnpadLayer": resnet.UnpadLayer,
}

# =====================================================
# STORAGE
# =====================================================

capture = {}

# =====================================================
# PATCH FCST
# =====================================================

_original_compute_epsilon = fcst.compute_epsilon

def traced_compute_epsilon(
    x_t,
    x_0,
    t,
):

    if "x0_t" not in capture:

        capture["x_t"] = x_t.numpy()
        capture["x0_t"] = x_0.numpy()
        capture["t"] = int(t)

        print()
        print("=" * 80)
        print("CAPTURED DIFFUSION STATE")
        print("=" * 80)

        print("t:", capture["t"])

        print(
            "x_t mean/std:",
            float(tf.reduce_mean(x_t)),
            float(tf.math.reduce_std(x_t)),
        )

        print(
            "x0_t mean/std:",
            float(tf.reduce_mean(x_0)),
            float(tf.math.reduce_std(x_0)),
        )

    return _original_compute_epsilon(
        x_t,
        x_0,
        t,
    )

fcst.compute_epsilon = traced_compute_epsilon

# =====================================================
# HELPERS
# =====================================================

def compare(name, a, b):

    diff = a - b

    rmse = np.sqrt(
        np.mean(diff ** 2)
    )

    mae = np.mean(
        np.abs(diff)
    )

    bias = np.mean(diff)

    corr = np.corrcoef(
        a.ravel(),
        b.ravel(),
    )[0, 1]

    print()
    print(name)

    print("RMSE :", float(rmse))
    print("MAE  :", float(mae))
    print("BIAS :", float(bias))
    print("CORR :", float(corr))

# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# =====================================================
# INPUT
# =====================================================

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

X = build_operational_input(
    hrrr,
    gfs,
    lead_hour=1,
)

print()
print("=" * 80)
print("INPUT")
print("=" * 80)

print("shape:", X.shape)

print(
    "mean/std:",
    np.mean(X),
    np.std(X),
)

# =====================================================
# MODEL
# =====================================================

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

raw_model_output = model(
    X,
    training=False,
).numpy()

print()
print("=" * 80)
print("RAW MODEL OUTPUT")
print("=" * 80)

print(
    "mean/std:",
    np.mean(raw_model_output),
    np.std(raw_model_output),
)

# =====================================================
# TRACE X_model
# =====================================================

captured_X_model = {}

class ModelWrapper:

    def __init__(self, model):
        self.model = model

    def predict(self, x):

        if "X_model" not in captured_X_model:

            captured_X_model["X_model"] = (
                x.numpy()
            )

            print()
            print("=" * 80)
            print("CAPTURED X_MODEL")
            print("=" * 80)

            print(
                "shape:",
                x.shape,
            )

            print(
                "mean/std:",
                float(tf.reduce_mean(x)),
                float(tf.math.reduce_std(x)),
            )

        return self.model(
            x,
            training=False,
        )

wrapper = ModelWrapper(model)

# =====================================================
# FCST OBJECTS
# =====================================================

hrrr_loader = PreprocessedDataLoader(
    cfg["hrrr_npz"]
)

gfs_loader = PreprocessedDataLoader(
    cfg["gfs_npz"]
)

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

gfs_channels = (
    gfs["model_input"].shape[-1]
)

static_channels = (
    hrrr["model_input"].shape[-1]
    - predicted_channels
)

forecaster = WeatherForecaster(
    data_loader_hrrr=hrrr_loader,
    data_loader_gfs=gfs_loader,
    num_members=1,
    members=[0],
    batch_size=1,
    use_diffusion=True,
    lead_hours=1,
    predicted_channels=predicted_channels,
    gfs_channels=gfs_channels,
    static_channels=static_channels,
)

# =====================================================
# RUN
# =====================================================

print()
print("=" * 80)
print("RUN DIFFUSION")
print("=" * 80)

final_Xn = forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
).numpy()

# =====================================================
# RETRIEVE CAPTURED TENSORS
# =====================================================

X_model = captured_X_model["X_model"]
x0_t = capture["x0_t"]

# =====================================================
# COMPARISONS
# =====================================================

print()
print("=" * 80)
print("COMPARISONS")
print("=" * 80)

compare(
    "X vs X_model",
    X,
    X_model,
)

compare(
    "raw_model vs x0_t",
    raw_model_output,
    x0_t,
)

compare(
    "raw_model vs final_Xn",
    raw_model_output,
    final_Xn,
)

compare(
    "x0_t vs final_Xn",
    x0_t,
    final_Xn,
)

# =====================================================
# SAVE
# =====================================================

np.save("trace_X.npy", X)
np.save("trace_X_model.npy", X_model)
np.save("trace_raw_model.npy", raw_model_output)
np.save("trace_x0_t.npy", x0_t)
np.save("trace_final_Xn.npy", final_Xn)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
