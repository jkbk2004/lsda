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
    "x0_model_parity"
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
# TRACE X0
# =====================================================

captured = {}

_original_dpmpp_2m = fcst.dpmpp_2m

def traced_dpmpp_2m(
    Xn,
    x0_t,
    ti,
    prev_x0=None,
    prev_h=None,
):

    #
    # Capture first x0_t only
    #
    if "x0" not in captured:

        captured["x0"] = (
            x0_t.numpy()
        )

        print()
        print("=" * 80)
        print("CAPTURED X0")
        print("=" * 80)

        print(
            "shape:",
            x0_t.shape,
        )

        print(
            "mean/std:",
            float(tf.reduce_mean(x0_t)),
            float(tf.math.reduce_std(x0_t)),
        )

    return _original_dpmpp_2m(
        Xn,
        x0_t,
        ti,
        prev_x0=prev_x0,
        prev_h=prev_h,
    )

fcst.dpmpp_2m = traced_dpmpp_2m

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

# =====================================================
# INPUTS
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

# =====================================================
# RAW MODEL OUTPUT
# =====================================================

print()
print("=" * 80)
print("RAW MODEL OUTPUT")
print("=" * 80)

y_model = model(
    X,
    training=False,
).numpy()

print(
    "shape:",
    y_model.shape,
)

print(
    "mean/std:",
    np.mean(y_model),
    np.std(y_model),
)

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
# RUN DIFFUSION ONCE
# =====================================================

print()
print("=" * 80)
print("CAPTURE X0_T")
print("=" * 80)

forecast = forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
)

# =====================================================
# PARITY
# =====================================================

x0_t = captured["x0"]

print()
print("=" * 80)
print("MODEL VS X0_T")
print("=" * 80)

compare(
    "model_output vs x0_t",
    y_model,
    x0_t,
)

# =====================================================
# SAVE
# =====================================================

np.save(
    "raw_model_output.npy",
    y_model,
)

np.save(
    "captured_x0_t.npy",
    x0_t,
)

print()
print("saved raw_model_output.npy")
print("saved captured_x0_t.npy")

print()
print("=" * 80)
print("DONE")
print("=" * 80)
