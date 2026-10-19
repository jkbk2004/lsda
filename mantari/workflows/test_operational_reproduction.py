#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

import yaml
import numpy as np
import tensorflow as tf

import resnet

from mantari.full_latent_forecast_runtime_tf import (
    FullLatentForecastRuntimeTF,
)

#
# =====================================================
# CUSTOM OBJECTS
# =====================================================
#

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

#
# =====================================================
# CONFIG
# =====================================================
#

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

#
# =====================================================
# INPUT
# =====================================================
#

hrrr = np.load(
    cfg["hrrr_npz"],
    allow_pickle=True,
)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

model_input_hrrr = hrrr["model_input"]
model_input_gfs = gfs["model_input"]

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

nlat = model_input_hrrr.shape[1]
nlon = model_input_hrrr.shape[2]

rand_channel = np.ones(
    (
        1,
        nlat,
        nlon,
        predicted_channels,
    ),
    dtype=np.float32,
)

date_channel = np.ones(
    (1, nlat, nlon, 7),
    dtype=np.float32,
)

step_channel = np.ones(
    (1, nlat, nlon, 1),
    dtype=np.float32,
)

lead_channel = np.ones(
    (1, nlat, nlon, 1),
    dtype=np.float32,
)

X = np.concatenate(

    [
        model_input_hrrr[
            :, :, :, :predicted_channels
        ],

        model_input_gfs[
            0:1, :, :, :
        ],

        rand_channel,

        model_input_hrrr[
            :, :, :, predicted_channels:
        ],

        date_channel,

        step_channel,

        lead_channel,
    ],

    axis=-1,

).astype(np.float32)

#
# =====================================================
# LOAD MODEL
# =====================================================
#

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

#
# =====================================================
# DIRECT MODEL OUTPUT
# =====================================================
#

forecast_direct = model(
    X,
    training=False,
)

forecast_direct = (
    forecast_direct.numpy()
)

print()
print("=" * 80)
print("DIRECT MODEL")
print("=" * 80)

print(
    forecast_direct.shape
)

#
# =====================================================
# LATENT EXTRACTION
# =====================================================
#

probe = tf.keras.Model(

    inputs=model.input,

    outputs=[

        model.get_layer(
            "processed_inputs"
        ).output,

        model.get_layer(
            "encoder_0_maxpooling"
        ).output,

        model.get_layer(
            "encoder_1_maxpooling"
        ).output,

        model.get_layer(
            "encoder_2_maxpooling"
        ).output,

        model.get_layer(
            "time_bn_relu_relu"
        ).output,

        model.get_layer(
            "diff_inputs_scaled"
        ).output,

        model.get_layer(
            "noised_input_slice"
        ).output,
    ],
)

(
    processed,
    skip0,
    skip1,
    latent_b,
    time_vec,
    diff_scaled,
    noised,
) = probe(
    X,
    training=False,
)

state = {

    "processed":
        processed,

    "skip0":
        skip0,

    "skip1":
        skip1,

    "time_vec":
        time_vec,

    "diff_inputs_scaled":
        diff_scaled,

    "noised_input_slice":
        noised,
}

runtime = FullLatentForecastRuntimeTF(
    model
)

forecast_runtime = runtime.forecast_only(
    latent_b,
    state,
)

forecast_runtime = (
    forecast_runtime.numpy()
)

#
# =====================================================
# COMPARISON
# =====================================================
#

diff = (
    forecast_runtime
    - forecast_direct
)

rmse = np.sqrt(
    np.mean(
        diff ** 2
    )
)

bias = np.mean(
    diff
)

mae = np.mean(
    np.abs(diff)
)

corr = np.corrcoef(
    forecast_runtime.ravel(),
    forecast_direct.ravel(),
)[0, 1]

print()
print("=" * 80)
print("REPRODUCTION TEST")
print("=" * 80)

print(
    "forecast_runtime shape:",
    forecast_runtime.shape,
)

print(
    "forecast_direct shape:",
    forecast_direct.shape,
)

print()

print(
    f"RMSE : {rmse:.10f}"
)

print(
    f"MAE  : {mae:.10f}"
)

print(
    f"BIAS : {bias:.10f}"
)

print(
    f"CORR : {corr:.10f}"
)

print()

print(
    "diff min:",
    float(diff.min())
)

print(
    "diff max:",
    float(diff.max())
)

print(
    "diff mean:",
    float(diff.mean())
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
