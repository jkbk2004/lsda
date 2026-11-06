#!/usr/bin/env python3

from pathlib import Path
import sys
import logging

import numpy as np
import pandas as pd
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

from mantari.ls3dvar.observation_pipeline import (
    load_observations,
)

from mantari.ls3dvar.operators import (
    t2m_observation_operator,
)

from mantari.ls3dvar.time_features import (
    build_temporal_encodings,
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
    "x0_analysis_f01"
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

def rms(x):

    return float(
        np.sqrt(
            np.mean(
                np.asarray(x) ** 2
            )
        )
    )

class ModelWrapper:

    def __init__(self, model):
        self.model = model

    def predict(self, x):
        return self.model(
            x,
            training=False,
        )

def build_input_from_x0(
    x0_state,
    hrrr,
    gfs,
    lead_hour=1,
):

    hrrr_input = hrrr["model_input"]
    gfs_input = gfs["model_input"]

    predicted_channels = (
        len(hrrr["pl_vars"])
        * len(hrrr["levels"])
        + len(hrrr["sfc_vars"])
    )

    nlat = x0_state.shape[1]
    nlon = x0_state.shape[2]

    init_time = pd.to_datetime(
        str(hrrr["init_datetime"])
    )

    valid_time = (
        init_time
        + pd.Timedelta(hours=lead_hour)
    )

    (
        date_encoding,
        step_encoding,
        lead_encoding,
    ) = build_temporal_encodings(
        valid_time=valid_time,
        lead_hour=lead_hour,
        nlat=nlat,
        nlon=nlon,
    )

    diffusion_channels = (
        tf.random.stateless_normal(
            shape=(
                1,
                nlat,
                nlon,
                predicted_channels,
            ),
            seed=[0, 0],
            dtype=tf.float32,
        ).numpy()
    )

    return np.concatenate(
        [
            x0_state,
            gfs_input[0:1],
            diffusion_channels,
            hrrr_input[..., predicted_channels:],
            date_encoding,
            step_encoding,
            lead_encoding,
        ],
        axis=-1,
    ).astype(np.float32)


with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

OUTDIR = Path(
    cfg["outputs"]["directory"]
)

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

latent_a = np.load(
    OUTDIR /
    "latent_analysis.npy"
)

latent_a = tf.convert_to_tensor(
    latent_a,
    dtype=tf.float32,
)

x0_b = runtime.forecast_only(
    latent_b,
    state,
).numpy()

x0_a = runtime.forecast_only(
    latent_a,
    state,
).numpy()

obs_set, obs_y, obs_x = load_observations(
    cfg
)

y_obs = tf.constant(
    obs_set.values(),
    dtype=tf.float32,
)

wrapper = ModelWrapper(
    model
)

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

X_bg = build_input_from_x0(
    x0_b,
    hrrr,
    gfs,
    lead_hour=1,
)

X_an = build_input_from_x0(
    x0_a,
    hrrr,
    gfs,
    lead_hour=1,
)

forecaster_b = WeatherForecaster(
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

forecast_b = forecaster_b.predict(
    wrapper,
    tf.convert_to_tensor(
        X_bg,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
).numpy()

forecaster_a = WeatherForecaster(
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

forecast_a = forecaster_a.predict(
    wrapper,
    tf.convert_to_tensor(
        X_an,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
).numpy()

hofx_b = t2m_observation_operator(
    tf.convert_to_tensor(
        forecast_b,
        dtype=tf.float32,
    ),
    obs_y,
    obs_x,
)

hofx_a = t2m_observation_operator(
    tf.convert_to_tensor(
        forecast_a,
        dtype=tf.float32,
    ),
    obs_y,
    obs_x,
)

innov_b = hofx_b - y_obs
innov_a = hofx_a - y_obs

bg_rms = rms(
    innov_b.numpy()
)

an_rms = rms(
    innov_a.numpy()
)

print()
print("=" * 80)
print("OPERATIONAL F01 HOFX")
print("=" * 80)

print(
    "Background RMS:",
    bg_rms,
)

print(
    "Analysis RMS:",
    an_rms,
)

print(
    "Improvement (%):",
    100.0
    * (bg_rms - an_rms)
    / bg_rms,
)

pd.DataFrame(
    {
        "obs": y_obs.numpy(),
        "background": hofx_b.numpy(),
        "analysis": hofx_a.numpy(),
        "innovation_background": innov_b.numpy(),
        "innovation_analysis": innov_a.numpy(),
    }
).to_csv(
    OUTDIR /
    "operational_f01_hofx.csv",
    index=False,
)

print()
print(
    "saved operational_f01_hofx.csv"
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
