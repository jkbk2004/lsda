#!/usr/bin/env python3

from pathlib import Path
import sys

import yaml
import numpy as np
import tensorflow as tf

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

def rmse(a, b):

    return float(
        np.sqrt(
            np.mean(
                (a - b) ** 2
            )
        )
    )


def mae(a, b):

    return float(
        np.mean(
            np.abs(a - b)
        )
    )


def bias(a, b):

    return float(
        np.mean(
            a - b
        )
    )


def corr(a, b):

    return float(
        np.corrcoef(
            a.ravel(),
            b.ravel(),
        )[0, 1]
    )

# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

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
# BUILD INPUT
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
)

print()
print(
    "input shape:",
    X.shape,
)

# =====================================================
# FULL KERAS MODEL
# =====================================================

print()
print("=" * 80)
print("KERAS MODEL")
print("=" * 80)

y_model = model(
    X,
    training=False,
)

y_model = y_model.numpy()

print(
    "model output:",
    y_model.shape,
)

# =====================================================
# LATENT EXTRACTION
# =====================================================

print()
print("=" * 80)
print("LATENT EXTRACTION")
print("=" * 80)

latent, state = extract_latent(
    model,
    X,
)

print(
    "latent:",
    latent.shape,
)

# =====================================================
# RUNTIME RECONSTRUCTION
# =====================================================

print()
print("=" * 80)
print("RUNTIME RECONSTRUCTION")
print("=" * 80)

runtime = (
    FullLatentForecastRuntimeTF(
        model
    )
)

y_runtime = (
    runtime
    .forecast_only(
        latent,
        state,
    )
    .numpy()
)

print(
    "runtime output:",
    y_runtime.shape,
)

# =====================================================
# GLOBAL PARITY
# =====================================================

print()
print("=" * 80)
print("GLOBAL PARITY")
print("=" * 80)

print(
    "RMSE :",
    rmse(
        y_runtime,
        y_model,
    )
)

print(
    "MAE  :",
    mae(
        y_runtime,
        y_model,
    )
)

print(
    "BIAS :",
    bias(
        y_runtime,
        y_model,
    )
)

print(
    "CORR :",
    corr(
        y_runtime,
        y_model,
    )
)

print()

print(
    "model mean/std:",
    np.mean(y_model),
    np.std(y_model),
)

print(
    "runtime mean/std:",
    np.mean(y_runtime),
    np.std(y_runtime),
)

# =====================================================
# CHANNEL PARITY
# =====================================================

print()
print("=" * 80)
print("CHANNEL PARITY")
print("=" * 80)

channels = [
    0,
    10,
    25,
    50,
    75,
    100,
    123,
    137,
]

for c in channels:

    r = rmse(
        y_runtime[..., c],
        y_model[..., c],
    )

    cc = corr(
        y_runtime[..., c],
        y_model[..., c],
    )

    print(
        f"channel={c:3d} "
        f"rmse={r:12.6f} "
        f"corr={cc:12.6f}"
    )

# =====================================================
# MAX ABS ERROR
# =====================================================

maxabs = np.max(
    np.abs(
        y_runtime
        - y_model
    )
)

print()
print("=" * 80)
print("MAX ERROR")
print("=" * 80)

print(
    "maxabs:",
    float(maxabs),
)

# =====================================================
# SAVE
# =====================================================

np.save(
    "model_output.npy",
    y_model,
)

np.save(
    "runtime_output.npy",
    y_runtime,
)

print()
print(
    "saved model_output.npy"
)

print(
    "saved runtime_output.npy"
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
