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

fcst.logger = logging.getLogger("diff_input")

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

capture = {}

# =====================================================
# CAPTURE X_MODEL
# =====================================================

class CaptureWrapper:

    def __init__(self, model):
        self.model = model

    def predict(self, x):

        if "X_model" not in capture:

            capture["X_model"] = x.numpy()

            print()
            print("=" * 80)
            print("CAPTURED X_MODEL")
            print("=" * 80)

            print(
                "shape:",
                x.shape,
            )

        return self.model(
            x,
            training=False,
        )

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

    print(
        f"{name:20s} "
        f"RMSE={rmse:12.6f} "
        f"MAE={mae:12.6f} "
        f"BIAS={bias:12.6f} "
        f"CORR={corr:12.6f}"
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

# =====================================================
# MODEL
# =====================================================

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

wrapper = CaptureWrapper(model)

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
# RUN ONCE
# =====================================================

forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
)

X_model = capture["X_model"]

# =====================================================
# SPLIT CHANNELS
# =====================================================

idx = 0

pred_slice = slice(idx, idx + predicted_channels)
idx += predicted_channels

forcing_slice = slice(idx, idx + gfs_channels)
idx += gfs_channels

diff_slice = slice(idx, idx + predicted_channels)
idx += predicted_channels

static_slice = slice(idx, idx + static_channels)
idx += static_channels

date_slice = slice(idx, idx + 7)
idx += 7

step_slice = slice(idx, idx + 1)
idx += 1

lead_slice = slice(idx, idx + 1)

print()
print("=" * 80)
print("SECTION PARITY")
print("=" * 80)

compare(
    "predicted",
    X[..., pred_slice],
    X_model[..., pred_slice],
)

compare(
    "forcing",
    X[..., forcing_slice],
    X_model[..., forcing_slice],
)

compare(
    "diffusion",
    X[..., diff_slice],
    X_model[..., diff_slice],
)

compare(
    "static",
    X[..., static_slice],
    X_model[..., static_slice],
)

compare(
    "date",
    X[..., date_slice],
    X_model[..., date_slice],
)

compare(
    "step",
    X[..., step_slice],
    X_model[..., step_slice],
)

compare(
    "lead",
    X[..., lead_slice],
    X_model[..., lead_slice],
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
