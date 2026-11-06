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

from mantari.ls3dvar.objective import (
    compute_cost,
)

from mantari.ls3dvar.solver import (
    LS3DVARSolver,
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

OUTER_LOOPS = 1
INNER_MAXITER = 50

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

fcst.logger = logging.getLogger("outerloop")

if not fcst.logger.handlers:
    fcst.logger.addHandler(
        logging.StreamHandler()
    )

fcst.logger.setLevel(logging.INFO)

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
    fixed_noise,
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
        init_time +
        pd.Timedelta(hours=lead_hour)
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

    return np.concatenate(
        [
            x0_state,
            gfs_input[0:1],
            fixed_noise,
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

fixed_noise = np.load(
    "operational_diffusion_block.npy"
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

wrapper = ModelWrapper(model)

runtime = FullLatentForecastRuntimeTF(
    model
)

latent_b, state = extract_latent(
    model,
    X,
)

#
obs = load_observations(
    cfg
)

t2m_obs = obs["t2m_obs"]

obs_y = obs["t2m_y"]
obs_x = obs["t2m_x"]

print()
print("=" * 80)
print("OBSERVATION COUNTS")
print("=" * 80)

print(
    "T2M observations:",
    len(
        t2m_obs
    )
)

print(
    "D2M observations:",
    len(
        obs["d2m_obs"]
    )
)

y_obs = tf.constant(
    np.array(
        [
            o.value
            for o in t2m_obs
        ],
        dtype=np.float32,
    ),
    dtype=tf.float32,
)

sigma_obs = tf.constant(
    np.maximum(
        np.array(
            [
                o.error
                for o in t2m_obs
            ],
            dtype=np.float32,
        ),
        cfg["ls3dvar"][
            "minimum_observation_error"
        ],
    ),
    dtype=tf.float32,
)
#

solver = LS3DVARSolver(
    runtime
)

history = []

for outer in range(OUTER_LOOPS):

    print()
    print("=" * 80)
    print(f"OUTER LOOP {outer}")
    print("=" * 80)

    latent_a, result, inner_history = (
        solver.solve(
            latent_background=latent_b,
            state=state,
            obs_y=obs_y,
            obs_x=obs_x,
            y_obs=y_obs,
            sigma_obs=sigma_obs,
            sigma_b=cfg["ls3dvar"]["sigma_b"],
            operator=t2m_observation_operator,
            objective_function=compute_cost,
            max_iters=INNER_MAXITER,
        )
    )

    x0_b = runtime.forecast_only(
        latent_b,
        state,
    ).numpy()

    x0_a = runtime.forecast_only(
        latent_a,
        state,
    ).numpy()

    X_bg = build_input_from_x0(
        x0_b,
        hrrr,
        gfs,
        fixed_noise,
        lead_hour=1,
    )

    X_an = build_input_from_x0(
        x0_a,
        hrrr,
        gfs,
        fixed_noise,
        lead_hour=1,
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

    bg_rms = rms(
        (hofx_b - y_obs).numpy()
    )

    an_rms = rms(
        (hofx_a - y_obs).numpy()
    )

    improvement = (
        100.0
        * (bg_rms - an_rms)
        / bg_rms
    )

    print(
        f"Background RMS = {bg_rms:.6f}"
    )

    print(
        f"Analysis RMS   = {an_rms:.6f}"
    )

    print(
        f"Improvement %  = {improvement:.3f}"
    )

    history.append(
        {
            "outer_loop": outer,
            "background_rms": bg_rms,
            "analysis_rms": an_rms,
            "improvement_pct": improvement,
            "inner_iterations": result.nit,
            "success": result.success,
        }
    )

    latent_b = tf.identity(
        latent_a
    )

pd.DataFrame(
    history
).to_csv(
    OUTDIR /
    "outer_loop_history.csv",
    index=False,
)

print()
print(
    pd.DataFrame(history)
)
