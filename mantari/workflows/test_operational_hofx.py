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

from mantari.fcst_emulator import (
    ForecastEmulator,
)

import src.fcst as fcst

from src.fcst import (
    WeatherForecaster,
    PreprocessedDataLoader,
)

# =====================================================
# LOGGER
# =====================================================

fcst.logger = logging.getLogger("hofx")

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
# LOAD CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# =====================================================
# LOAD INPUTS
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

# =====================================================
# MODEL
# =====================================================

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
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
# FORECASTER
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
# OPERATIONAL FORECAST
# =====================================================

forecast = forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
)

forecast_np = forecast.numpy()

print()
print("=" * 80)
print("FORECAST")
print("=" * 80)

print(
    "shape:",
    forecast_np.shape,
)

print(
    "mean/std:",
    np.mean(forecast_np),
    np.std(forecast_np),
)

# =====================================================
# EMULATOR
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds = emulator.run(
    forecast_np
)

# =====================================================
# SAMPLE HOFX
# =====================================================

print()
print("=" * 80)
print("HOFX SAMPLE")
print("=" * 80)

t2m = ds["T2M"].values.squeeze()

ny, nx = t2m.shape

stations = [
    (ny // 4, nx // 4),
    (ny // 2, nx // 2),
    (3 * ny // 4, 3 * nx // 4),
]

hofx = []

for iy, ix in stations:

    value = float(
        t2m[iy, ix]
    )

    hofx.append(value)

    print(
        f"({iy},{ix}) = {value:.3f}"
    )

# =====================================================
# GRADIENT TEST
# =====================================================

print()
print("=" * 80)
print("GRADIENT TEST")
print("=" * 80)

X_tf = tf.Variable(
    X,
    dtype=tf.float32,
)

try:

    with tf.GradientTape() as tape:

        tape.watch(X_tf)

        y = model(
            X_tf,
            training=False,
        )

        cost = tf.reduce_mean(y)

    grad = tape.gradient(
        cost,
        X_tf,
    )

    if grad is None:

        print(
            "Gradient: NONE"
        )

    else:

        grad_np = grad.numpy()

        print(
            "Gradient exists"
        )

        print(
            "shape:",
            grad_np.shape,
        )

        print(
            "norm:",
            np.linalg.norm(
                grad_np
            )
        )

except Exception as e:

    print(
        "Gradient failed:"
    )

    print(e)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
