#!/usr/bin/env python3

from pathlib import Path
import sys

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

from mantari.ls3dvar.latent_extractor import (
    extract_latent,
)

from mantari.full_latent_forecast_runtime_tf import (
    FullLatentForecastRuntimeTF,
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
# HELPERS
# =====================================================

def summarize(name, x):

    print()
    print(name)

    print(
        "shape:",
        tuple(x.shape),
    )

    print(
        "mean:",
        float(tf.reduce_mean(x)),
    )

    print(
        "std:",
        float(tf.math.reduce_std(x)),
    )


def compare(name, a, b):

    diff = a - b

    rmse = float(
        tf.sqrt(
            tf.reduce_mean(
                diff ** 2
            )
        )
    )

    print(
        f"{name:30s} RMSE={rmse:.6f}"
    )


# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

# =====================================================
# MODEL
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

# =====================================================
# LATENT EXTRACTION
# =====================================================

latent, state = extract_latent(
    model,
    X,
)

print()
print("=" * 80)
print("ENCODER STATE")
print("=" * 80)

summarize("latent", latent)

for key, value in state.items():

    summarize(key, value)

# =====================================================
# BASE FORECAST
# =====================================================

runtime = FullLatentForecastRuntimeTF(
    model
)

base = runtime.forecast_only(
    latent,
    state,
)

print()
print("=" * 80)
print("BASE FORECAST")
print("=" * 80)

summarize(
    "forecast",
    base,
)

# =====================================================
# PERTURBATIONS
# =====================================================

print()
print("=" * 80)
print("STATE SENSITIVITY")
print("=" * 80)

EPS = 0.05

for key in state.keys():

    perturbed_state = {
        k: tf.identity(v)
        for k, v in state.items()
    }

    perturbed_state[key] = (
        perturbed_state[key]
        + EPS
    )

    y = runtime.forecast_only(
        latent,
        perturbed_state,
    )

    compare(
        f"{key:20s}",
        y,
        base,
    )

# =====================================================
# LATENT PERTURBATION
# =====================================================

print()
print("=" * 80)
print("LATENT SENSITIVITY")
print("=" * 80)

latent_perturbed = latent + EPS

y_latent = runtime.forecast_only(
    latent_perturbed,
    state,
)

compare(
    "latent",
    y_latent,
    base,
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
