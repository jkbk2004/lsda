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

from mantari.ls3dvar.latent_extractor import (
    extract_latent,
)

from mantari.full_latent_forecast_runtime_tf import (
    FullLatentForecastRuntimeTF,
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
    "latent_mapping"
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
        np.mean(
            diff ** 2
        )
    )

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
        "CORR:",
        float(corr),
    )

    print(
        "BIAS:",
        float(
            np.mean(diff)
        ),
    )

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

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

background_state = hrrr[
    "model_input"
][
    ...,
    :predicted_channels
]

X = build_operational_input(
    hrrr,
    gfs,
    lead_hour=1,
)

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
# LATENT
# =====================================================

latent_b, latent_state = (
    extract_latent(
        model,
        X,
    )
)

runtime = (
    FullLatentForecastRuntimeTF(
        model
    )
)

candidate_state = (
    runtime
    .forecast_only(
        latent_b,
        latent_state,
    )
    .numpy()
)

# =====================================================
# SUMMARY
# =====================================================

print()
print("=" * 80)
print("LATENT STATE MAPPING")
print("=" * 80)

summarize(
    "background_state",
    background_state,
)

summarize(
    "candidate_state",
    candidate_state,
)

compare(
    "candidate vs background",
    candidate_state,
    background_state,
)

# =====================================================
# WEATHERFORECASTER
# =====================================================

hrrr_loader = PreprocessedDataLoader(
    cfg["hrrr_npz"]
)

gfs_loader = PreprocessedDataLoader(
    cfg["gfs_npz"]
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

wrapper = ModelWrapper(
    model
)

# =====================================================
# OPERATIONAL F01
# =====================================================

f01 = forecaster.predict(
    wrapper,
    tf.convert_to_tensor(
        X,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
).numpy()

summarize(
    "operational_f01",
    f01,
)

compare(
    "candidate vs operational_f01",
    candidate_state,
    f01,
)

compare(
    "background vs operational_f01",
    background_state,
    f01,
)

# =====================================================
# SAVE
# =====================================================

np.save(
    "candidate_state.npy",
    candidate_state,
)

np.save(
    "background_state.npy",
    background_state,
)

np.save(
    "operational_f01.npy",
    f01,
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
