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

# =====================================================
# GPU MEMORY GROWTH
# =====================================================

gpus = tf.config.list_physical_devices("GPU")

if gpus:

    try:

        for gpu in gpus:
            tf.config.experimental.set_memory_growth(
                gpu,
                True,
            )

        print()
        print("=" * 80)
        print("GPU MEMORY GROWTH ENABLED")
        print("=" * 80)

        for gpu in gpus:
            print(gpu)

    except RuntimeError as e:

        print(
            "GPU setup failed:"
        )

        print(e)

# =====================================================
# PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(
    0,
    str(PROJECT_ROOT),
)

sys.path.insert(
    0,
    str(SRC_DIR),
)

# =====================================================
# IMPORTS
# =====================================================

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
    "hofx_grad"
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
# CONFIG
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

print(
    "shape:",
    X.shape,
)

print(
    "mean:",
    np.mean(X),
)

print(
    "std:",
    np.std(X),
)

# =====================================================
# LOAD MODEL
# =====================================================

print()
print("=" * 80)
print("LOAD MODEL")
print("=" * 80)

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

# =====================================================
# MODEL WRAPPER
# =====================================================

class ModelWrapper:

    def __init__(
        self,
        model,
    ):
        self.model = model

    def predict(
        self,
        x,
    ):
        return self.model(
            x,
            training=False,
        )

wrapper = ModelWrapper(
    model,
)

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
# FORWARD PASS
# =====================================================

print()
print("=" * 80)
print("FORWARD PASS")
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

forecast_np = forecast.numpy()

print(
    "forecast shape:",
    forecast_np.shape,
)

print(
    "forecast mean:",
    np.mean(forecast_np),
)

print(
    "forecast std:",
    np.std(forecast_np),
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

        forecast = forecaster.predict(
            wrapper,
            X_tf,
            members=[0],
            hour=1,
        )

        #
        # Single gridpoint loss
        # Much cheaper than reduce_mean()
        #

        loss = forecast[
            0,
            133,
            123,
            0,
        ]

    grad = tape.gradient(
        loss,
        X_tf,
    )

    if grad is None:

        print()
        print(
            "RESULT: GRADIENT IS NONE"
        )

        print(
            "predict() breaks autodiff"
        )

    else:

        grad_np = grad.numpy()

        print()
        print(
            "RESULT: GRADIENT EXISTS"
        )

        print(
            "loss:",
            float(loss),
        )

        print(
            "gradient shape:",
            grad_np.shape,
        )

        print(
            "gradient norm:",
            np.linalg.norm(
                grad_np
            ),
        )

        print(
            "gradient mean:",
            np.mean(
                grad_np
            ),
        )

        print(
            "gradient std:",
            np.std(
                grad_np
            ),
        )

        print(
            "gradient maxabs:",
            np.max(
                np.abs(
                    grad_np
                )
            ),
        )

        print()
        print(
            "sample gradients:"
        )

        print(
            grad_np[
                0,
                133,
                123,
                -10:
            ]
        )

except Exception as e:

    print()
    print(
        "GRADIENT FAILURE"
    )

    print(
        type(e).__name__
    )

    print(str(e))

print()
print("=" * 80)
print("DONE")
print("=" * 80)
