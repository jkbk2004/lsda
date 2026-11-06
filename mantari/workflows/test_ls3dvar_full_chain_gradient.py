#!/usr/bin/env python3

from pathlib import Path
import sys
import time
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

from mantari.ls3dvar.latent_extractor import (
    extract_latent,
)

from mantari.full_latent_forecast_runtime_tf import (
    FullLatentForecastRuntimeTF,
)

from mantari.ls3dvar.observation_pipeline import (
    load_observations,
)

from mantari.ls3dvar.operators import (
    t2m_observation_operator,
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
    "full_chain_grad"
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

runtime = FullLatentForecastRuntimeTF(
    model
)

latent_b, state = extract_latent(
    model,
    X,
)

latent = tf.Variable(
    latent_b,
    dtype=tf.float32,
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
# OBS
# =====================================================

obs_set, obs_y, obs_x = (
    load_observations(cfg)
)

y_obs = tf.constant(
    obs_set.values(),
    dtype=tf.float32,
)

# =====================================================
# TIMING
# =====================================================

print()
print("=" * 80)
print("FORWARD + GRADIENT TEST")
print("=" * 80)

try:

    t0 = time.time()

    with tf.GradientTape() as tape:

        tape.watch(latent)

        #
        # x0_t
        #
        x0_t = runtime.forecast_only(
            latent,
            state,
        )

        #
        # full operational sampler
        #
        Xn = forecaster.predict(
            wrapper,
            tf.convert_to_tensor(
                X,
                dtype=tf.float32,
            ),
            members=[0],
            hour=1,
        )

        #
        # Ho(x)
        #
        hofx = t2m_observation_operator(
            Xn,
            obs_y,
            obs_x,
        )

        innovation = (
            hofx - y_obs
        )

        J = tf.reduce_mean(
            innovation ** 2
        )

    forward_time = (
        time.time() - t0
    )

    t1 = time.time()

    grad = tape.gradient(
        J,
        latent,
    )

    gradient_time = (
        time.time() - t1
    )

    print()
    print(
        "cost:",
        float(J)
    )

    print()
    print(
        "forward time:",
        forward_time
    )

    print(
        "gradient time:",
        gradient_time
    )

    if grad is None:

        print()
        print(
            "GRADIENT = NONE"
        )

    else:

        grad_np = grad.numpy()

        print()
        print(
            "gradient shape:",
            grad_np.shape
        )

        print(
            "norm:",
            np.linalg.norm(
                grad_np
            )
        )

except Exception as e:

    print()
    print(
        "FULL CHAIN FAILED"
    )

    print(
        type(e).__name__
    )

    print(e)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
