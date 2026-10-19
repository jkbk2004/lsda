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
# PATCH FCST SAMPLER
# =====================================================

trace = []

_original_dpmpp_2m = fcst.dpmpp_2m


def traced_dpmpp_2m(
    Xn,
    x0_t,
    ti,
    prev_x0=None,
    prev_h=None,
):

    record = {
        "step": int(ti),
        "x0_mean": float(
            tf.reduce_mean(x0_t)
        ),
        "x0_std": float(
            tf.math.reduce_std(x0_t)
        ),
        "xn_mean": float(
            tf.reduce_mean(Xn)
        ),
        "xn_std": float(
            tf.math.reduce_std(Xn)
        ),
    }

    trace.append(record)

    print()

    print(
        f"STEP={record['step']:02d}"
    )

    print(
        "x0 mean/std:",
        record["x0_mean"],
        record["x0_std"],
    )

    print(
        "Xn mean/std:",
        record["xn_mean"],
        record["xn_std"],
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
# LOGGER
# =====================================================

fcst.logger = logging.getLogger(
    "sampler_trace"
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
# NPZ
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

# ====================================================
# RUN
# =====================================================

print()
print("=" * 80)
print("RUN DIFFUSION")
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

print()
print("=" * 80)
print("TRACE SUMMARY")
print("=" * 80)

for rec in trace:

    print(
        f"step={rec['step']:02d} "
        f"x0_mean={rec['x0_mean']:.6f} "
        f"x0_std={rec['x0_std']:.6f} "
        f"xn_mean={rec['xn_mean']:.6f} "
        f"xn_std={rec['xn_std']:.6f}"
    )

print()
print("=" * 80)
print("FINAL FORECAST")
print("=" * 80)

print(
    "mean:",
    float(
        tf.reduce_mean(
            forecast
        )
    )
)

print(
    "std:",
    float(
        tf.math.reduce_std(
            forecast
        )
    )
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
