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

fcst.logger = logging.getLogger(
    "diffusion_block"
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
# STORAGE
# =====================================================

capture = {}

# =====================================================
# CAPTURE X_MODEL
# =====================================================

class CaptureWrapper:

    def __init__(self, model):
        self.model = model

    def predict(self, x):

        if "X_model" not in capture:

            capture["X_model"] = (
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

        return self.model(
            x,
            training=False,
        )

# =====================================================
# HELPERS
# =====================================================

def summarize(name, x):

    print()
    print(name)

    print(
        "shape:",
        x.shape,
    )

    print(
        "mean:",
        float(np.mean(x)),
    )

    print(
        "std:",
        float(np.std(x)),
    )

    print(
        "min:",
        float(np.min(x)),
    )

    print(
        "max:",
        float(np.max(x)),
    )


def compare(name, a, b):

    diff = a - b

    rmse = np.sqrt(
        np.mean(diff ** 2)
    )

    mae = np.mean(
        np.abs(diff)
    )

    bias = np.mean(diff)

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

# =====================================================
# MODEL
# =====================================================

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

wrapper = CaptureWrapper(
    model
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
# DIFFUSION SLICE
# =====================================================

start = predicted_channels + gfs_channels
end = start + predicted_channels

diff_block_input = X[
    ...,
    start:end,
]

diff_block_oper = X_model[
    ...,
    start:end,
]

# =====================================================
# REPORT
# =====================================================

print()
print("=" * 80)
print("DIFFUSION BLOCK")
print("=" * 80)

summarize(
    "ls3dvar diffusion block",
    diff_block_input,
)

summarize(
    "operational diffusion block",
    diff_block_oper,
)

compare(
    "diffusion parity",
    diff_block_input,
    diff_block_oper,
)

# =====================================================
# SAVE
# =====================================================

np.save(
    "ls3dvar_diffusion_block.npy",
    diff_block_input,
)

np.save(
    "operational_diffusion_block.npy",
    diff_block_oper,
)

print()
print("saved ls3dvar_diffusion_block.npy")
print("saved operational_diffusion_block.npy")

print()
print("=" * 80)
print("DONE")
print("=" * 80)
