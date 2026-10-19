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
        float(
            np.mean(x)
        ),
    )

    print(
        "std:",
        float(
            np.std(x)
        ),
    )

    print(
        "min:",
        float(
            np.min(x)
        ),
    )

    print(
        "max:",
        float(
            np.max(x)
        ),
    )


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

print()
print(
    "input shape:",
    X.shape,
)

# =====================================================
# KERAS GRAPH PROBE
# =====================================================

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

        model.output,
    ],
)

(
    processed_k,
    skip0_k,
    skip1_k,
    latent_k,
    time_vec_k,
    diff_scaled_k,
    noised_k,
    model_output_k,
) = probe(
    X,
    training=False,
)

# =====================================================
# RUNTIME
# =====================================================

latent_r, state_r = extract_latent(
    model,
    X,
)

runtime = FullLatentForecastRuntimeTF(
    model
)

runtime_output = runtime.forecast_only(
    latent_r,
    state_r,
)

# =====================================================
# SUMMARY
# =====================================================

print()
print("=" * 80)
print("GRAPH NODES")
print("=" * 80)

summarize(
    "processed",
    processed_k.numpy(),
)

summarize(
    "skip0",
    skip0_k.numpy(),
)

summarize(
    "skip1",
    skip1_k.numpy(),
)

summarize(
    "latent",
    latent_k.numpy(),
)

summarize(
    "time_vec",
    time_vec_k.numpy(),
)

summarize(
    "diff_scaled",
    diff_scaled_k.numpy(),
)

summarize(
    "noised",
    noised_k.numpy(),
)

summarize(
    "keras_output",
    model_output_k.numpy(),
)

summarize(
    "runtime_output",
    runtime_output.numpy(),
)

# =====================================================
# PARITY
# =====================================================

print()
print("=" * 80)
print("NODE PARITY")
print("=" * 80)

compare(
    "latent",
    latent_r.numpy(),
    latent_k.numpy(),
)

compare(
    "processed",
    state_r["processed"].numpy(),
    processed_k.numpy(),
)

compare(
    "skip0",
    state_r["skip0"].numpy(),
    skip0_k.numpy(),
)

compare(
    "skip1",
    state_r["skip1"].numpy(),
    skip1_k.numpy(),
)

compare(
    "time_vec",
    state_r["time_vec"].numpy(),
    time_vec_k.numpy(),
)

compare(
    "diff_inputs_scaled",
    state_r["diff_inputs_scaled"].numpy(),
    diff_scaled_k.numpy(),
)

compare(
    "noised_input_slice",
    state_r["noised_input_slice"].numpy(),
    noised_k.numpy(),
)

compare(
    "runtime_output_vs_model",
    runtime_output.numpy(),
    model_output_k.numpy(),
)

# =====================================================
# SAVE
# =====================================================

np.save(
    "graph_latent.npy",
    latent_k.numpy(),
)

np.save(
    "graph_model_output.npy",
    model_output_k.numpy(),
)

np.save(
    "graph_runtime_output.npy",
    runtime_output.numpy(),
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
