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

from mantari.fcst_emulator import (
    ForecastEmulator,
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
    "operational_hofx"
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

def rms(x):

    return float(
        np.sqrt(
            np.mean(
                x ** 2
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

# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:

    cfg = yaml.safe_load(f)

OUTDIR = Path(
    cfg["outputs"]["directory"]
)

# =====================================================
# LOAD ANALYSIS PRODUCTS
# =====================================================

forecast_b = np.load(
    OUTDIR / "forecast_background.npy"
)

forecast_a = np.load(
    OUTDIR / "forecast_analysis.npy"
)

print()
print("=" * 80)
print("INPUT STATES")
print("=" * 80)

print(
    "background:",
    forecast_b.shape,
)

print(
    "analysis:",
    forecast_a.shape,
)

print(
    "increment rms:",
    np.sqrt(
        np.mean(
            (forecast_a - forecast_b) ** 2
        )
    )
)

# =====================================================
# LOAD MODEL
# =====================================================

model = tf.keras.models.load_model(
    cfg["forecast_engine"]["model_path"],
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

wrapper = ModelWrapper(model)

# =====================================================
# FCST OBJECTS
# =====================================================

hrrr_loader = PreprocessedDataLoader(
    cfg["hrrr_npz"]
)

gfs_loader = PreprocessedDataLoader(
    cfg["gfs_npz"]
)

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

gfs_channels = (
    gfs["model_input"].shape[-1]
)

static_channels = (
    hrrr["model_input"].shape[-1]
    - predicted_channels
)

# =====================================================
# BACKGROUND F01
# =====================================================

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

forecast_b_f01 = forecaster_b.predict(
    wrapper,
    tf.convert_to_tensor(
        forecast_b,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
).numpy()

# =====================================================
# ANALYSIS F01
# =====================================================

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

forecast_a_f01 = forecaster_a.predict(
    wrapper,
    tf.convert_to_tensor(
        forecast_a,
        dtype=tf.float32,
    ),
    members=[0],
    hour=1,
).numpy()

# =====================================================
# EMULATOR
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_b = emulator.run(
    forecast_b_f01
)

ds_a = emulator.run(
    forecast_a_f01
)

# =====================================================
# OBSERVATIONS
# =====================================================

obs_file = (
    OUTDIR /
    "innovation_diagnostics.csv"
)

obs = pd.read_csv(
    obs_file
)

# station mapper output already used earlier
# assumes station index columns exist

required = {
    "iy",
    "ix",
    "obs",
}

if not required.issubset(
    obs.columns
):
    print()
    print(
        "Missing iy/ix station indices."
    )
    print(
        "Need station index export to run Ho(x)."
    )
    sys.exit(1)

# =====================================================
# HOFX
# =====================================================

hofx_b = []
hofx_a = []
y_obs = []

for _, row in obs.iterrows():

    iy = int(row["iy"])
    ix = int(row["ix"])

    y_obs.append(
        float(row["obs"])
    )

    hofx_b.append(
        float(
            ds_b["T2M"][
                0,
                0,
                iy,
                ix,
            ]
        )
    )

    hofx_a.append(
        float(
            ds_a["T2M"][
                0,
                0,
                iy,
                ix,
            ]
        )
    )

y_obs = np.asarray(y_obs)
hofx_b = np.asarray(hofx_b)
hofx_a = np.asarray(hofx_a)

innov_b = (
    hofx_b - y_obs
)

innov_a = (
    hofx_a - y_obs
)

# =====================================================
# RESULTS
# =====================================================

print()
print("=" * 80)
print("F01 OPERATIONAL HOFX")
print("=" * 80)

print(
    "Background RMS:",
    rms(innov_b)
)

print(
    "Analysis RMS:",
    rms(innov_a)
)

print(
    "Improvement (%):",
    100.0
    * (
        rms(innov_b)
        - rms(innov_a)
    )
    / rms(innov_b)
)

pd.DataFrame(
    {
        "obs": y_obs,
        "hofx_background": hofx_b,
        "hofx_analysis": hofx_a,
        "innovation_background": innov_b,
        "innovation_analysis": innov_a,
    }
).to_csv(
    OUTDIR /
    "operational_hofx_f01.csv",
    index=False,
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
