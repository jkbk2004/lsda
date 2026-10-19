#!/usr/bin/env python3

from pathlib import Path
import sys
import logging

import numpy as np
import tensorflow as tf
import yaml

PROJECT_ROOT = (
    Path(__file__).resolve().parents[2]
)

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

fcst.logger = logging.getLogger(
    "x0_internal"
)

if not fcst.logger.handlers:
    fcst.logger.addHandler(
        logging.StreamHandler()
    )

fcst.logger.setLevel(
    logging.INFO
)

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
# CAPTURE
# =====================================================

capture = {}

_original_compute_epsilon = (
    fcst.compute_epsilon
)

def traced_compute_epsilon(
    x_t,
    x_0,
    t,
):

    if "x0_t" not in capture:

        capture["x_t"] = (
            x_t.numpy()
        )

        capture["x0_t"] = (
            x_0.numpy()
        )

        #capture["t"] = int(
        #    t.numpy()
        #)

        capture["t"] = int(t)

        print()
        print("=" * 80)
        print("CAPTURED X0_T")
        print("=" * 80)

        print(
            "timestep:",
            capture["t"],
        )

        print(
            "x_t mean/std:",
            float(
                tf.reduce_mean(x_t)
            ),
            float(
                tf.math.reduce_std(x_t)
            ),
        )

        print(
            "x0_t mean/std:",
            float(
                tf.reduce_mean(x_0)
            ),
            float(
                tf.math.reduce_std(x_0)
            ),
        )

    return _original_compute_epsilon(
        x_t,
        x_0,
        t,
    )

fcst.compute_epsilon = (
    traced_compute_epsilon
)

# =====================================================
# HELPERS
# =====================================================

def compare(name, a, b):

    diff = a - b

    rmse = np.sqrt(
        np.mean(
            diff ** 2
        )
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

    print(
        "RMSE:",
        float(rmse),
    )

    print(
        "MAE:",
        float(mae),
    )

    print(
        "BIAS:",
        float(bias),
    )

    print(
        "CORR:",
        float(corr),
    )

# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:

    cfg = yaml.safe_load(f)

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

print(
    "shape:",
    X.shape,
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
    "shape:",
    raw_model_output.shape,
)

print(
    "mean/std:",
    np.mean(raw_model_output),
    np.std(raw_model_output),
)

# =====================================================
# FORECASTER SETUP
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

class ModelWrapper:

    def __init__(self, model):
        self.model = model

    def predict(self, x):
        return self.model(
            x,
            training=False,
        )

wrapper = ModelWrapper(model)
# =====================================================
# RUN DIFFUSION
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
# RETRIEVE CAPTURED X0
# =====================================================

x0_t = capture["x0_t"]

print()
print("=" * 80)
print("CAPTURED X0_T")
print("=" * 80)

print(
    "shape:",
    x0_t.shape,
)

print(
    "mean/std:",
    np.mean(x0_t),
    np.std(x0_t),
)

print()
print("=" * 80)
print("FINAL XN")
print("=" * 80)

print(
    "shape:",
    final_Xn.shape,
)

print(
    "mean/std:",
    np.mean(final_Xn),
    np.std(final_Xn),
)

# =====================================================
# PARITY TESTS
# =====================================================

print()
print("=" * 80)
print("PARITY")
print("=" * 80)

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

np.save(
    "debug_raw_model.npy",
    raw_model_output,
)

np.save(
    "debug_x0_t.npy",
    x0_t,
)

np.save(
    "debug_final_Xn.npy",
    final_Xn,
)

print()
print(
    "saved debug_raw_model.npy"
)

print(
    "saved debug_x0_t.npy"
)

print(
    "saved debug_final_Xn.npy"
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
