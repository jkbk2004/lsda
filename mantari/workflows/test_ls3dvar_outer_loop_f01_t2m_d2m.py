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
    d2m_observation_operator,
    pres_observation_operator,
)

from mantari.ls3dvar.objective_t2m_d2m import (
    compute_cost_t2m_d2m,
)

from mantari.ls3dvar.solver_t2m_d2m import (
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

def evaluate_t2m_d2m(
    forecast_b,
    forecast_a,
    obs,
    t2m_y_obs,
    d2m_y_obs,
):
    #
    # T2M
    #
    hofx_t2m_b = t2m_observation_operator(
        tf.convert_to_tensor(
            forecast_b,
            dtype=tf.float32,
        ),
        obs["t2m_y"],
        obs["t2m_x"],
    )

    hofx_t2m_a = t2m_observation_operator(
        tf.convert_to_tensor(
            forecast_a,
            dtype=tf.float32,
        ),
        obs["t2m_y"],
        obs["t2m_x"],
    )

    #
    # D2M
    #
    hofx_d2m_b = d2m_observation_operator(
        tf.convert_to_tensor(
            forecast_b,
            dtype=tf.float32,
        ),
        obs["d2m_y"],
        obs["d2m_x"],
    )

    hofx_d2m_a = d2m_observation_operator(
        tf.convert_to_tensor(
            forecast_a,
            dtype=tf.float32,
        ),
        obs["d2m_y"],
        obs["d2m_x"],
    )

    #
    # RMS
    #
    t2m_bg_rms = rms(
        (hofx_t2m_b - t2m_y_obs).numpy()
    )

    t2m_an_rms = rms(
        (hofx_t2m_a - t2m_y_obs).numpy()
    )

    d2m_bg_rms = rms(
        (hofx_d2m_b - d2m_y_obs).numpy()
    )

    d2m_an_rms = rms(
        (hofx_d2m_a - d2m_y_obs).numpy()
    )

    return {
        "t2m_bg_rms": t2m_bg_rms,
        "t2m_an_rms": t2m_an_rms,
        "d2m_bg_rms": d2m_bg_rms,
        "d2m_an_rms": d2m_an_rms,
    }

def evaluate_pressure(
    forecast,
    obs,
):
    """
    Validate pressure channel mapping.
    """

    hofx_ps = pres_observation_operator(
        tf.convert_to_tensor(
            forecast,
            dtype=tf.float32,
        ),
        obs["ps_y"],
        obs["ps_x"],
    )

    return {
        "min": float(
            tf.reduce_min(
                hofx_ps
            )
        ),
        "max": float(
            tf.reduce_max(
                hofx_ps
            )
        ),
        "mean": float(
            tf.reduce_mean(
                hofx_ps
            )
        ),
    }

def main():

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
    # Observations
    #
    obs = load_observations(
        cfg
    )

    t2m_obs = obs["t2m_obs"]
    d2m_obs = obs["d2m_obs"]
    ps_obs = obs["ps_obs"]

    print()
    print("=" * 80)
    print("OBSERVATION COUNTS")
    print("=" * 80)

    print(
        "T2M observations:",
        len(t2m_obs),
    )

    print(
        "D2M observations:",
        len(d2m_obs),
    )

    print(
        "PS observations:",
        len(ps_obs),
    )

    #
    # T2M
    #
    t2m_y_obs = tf.constant(
        np.array(
            [o.value for o in t2m_obs],
            dtype=np.float32,
        )
    )

    t2m_sigma_obs = tf.constant(
        np.maximum(
            np.array(
                [o.error for o in t2m_obs],
                dtype=np.float32,
            ),
            cfg["ls3dvar"][
                "minimum_observation_error"
            ],
        )
    )

    #
    # D2M
    #
    d2m_y_obs = tf.constant(
        np.array(
            [o.value for o in d2m_obs],
            dtype=np.float32,
        )
    )

    d2m_sigma_obs = tf.constant(
        np.maximum(
            np.array(
                [o.error for o in d2m_obs],
                dtype=np.float32,
            ),
            cfg["ls3dvar"][
                "minimum_observation_error"
            ],
        )
    )

    #
    # Pressure
    #
    ps_y_obs = tf.constant(
        np.array(
            [o.value for o in ps_obs],
            dtype=np.float32,
        )
    )

    ps_sigma_obs = tf.constant(
        np.maximum(
            np.array(
                [o.error for o in ps_obs],
                dtype=np.float32,
            ),
            cfg["ls3dvar"][
                "minimum_observation_error"
            ],
        )
    )

    #
    # Pressure channel validation
    #
    forecast_test = runtime.forecast_only(
        latent_b,
        state,
    )

    hofx_ps = pres_observation_operator(
        forecast_test,
        obs["ps_y"],
        obs["ps_x"],
    )

    print()
    print("=" * 80)
    print("PRESSURE CHECK")
    print("=" * 80)

    print(
        "min =",
        float(
            tf.reduce_min(
                hofx_ps
            )
        ),
    )

    print(
        "max =",
        float(
            tf.reduce_max(
                hofx_ps
            )
        ),
    )

    print(
        "mean =",
        float(
            tf.reduce_mean(
                hofx_ps
            )
        ),
    )

    solver = LS3DVARSolver(
        runtime
    )

    history = []

    for outer in range(
        OUTER_LOOPS
    ):

        print()
        print("=" * 80)
        print(
            f"OUTER LOOP {outer}"
        )
        print("=" * 80)

        latent_a, result, inner_history = (
            solver.solve_t2m_d2m(
                latent_background=latent_b,
                state=state,

                t2m_obs_y=obs["t2m_y"],
                t2m_obs_x=obs["t2m_x"],
                t2m_y_obs=t2m_y_obs,
                t2m_sigma_obs=t2m_sigma_obs,

                d2m_obs_y=obs["d2m_y"],
                d2m_obs_x=obs["d2m_x"],
                d2m_y_obs=d2m_y_obs,
                d2m_sigma_obs=d2m_sigma_obs,

                sigma_b=cfg["ls3dvar"][
                    "sigma_b"
                ],

                t2m_operator=
                t2m_observation_operator,

                d2m_operator=
                d2m_observation_operator,

                objective_function=
                compute_cost_t2m_d2m,

                max_iters=
                INNER_MAXITER,
            )
        )

        forecast_b = runtime.forecast_only(
            latent_b,
            state,
        ).numpy()

        forecast_a = runtime.forecast_only(
            latent_a,
            state,
        ).numpy()

        verification = evaluate_t2m_d2m(
            forecast_b,
            forecast_a,
            obs,
            t2m_y_obs,
            d2m_y_obs,
        )

        t2m_improvement = (
            100.0
            * (
                verification["t2m_bg_rms"]
                - verification["t2m_an_rms"]
            )
            / verification["t2m_bg_rms"]
        )

        d2m_improvement = (
            100.0
            * (
                verification["d2m_bg_rms"]
                - verification["d2m_an_rms"]
            )
            / verification["d2m_bg_rms"]
        )

        print()
        print("=" * 80)
        print("T2M VERIFICATION")
        print("=" * 80)

        print(
            f"Background RMS = "
            f"{verification['t2m_bg_rms']:.6f}"
        )

        print(
            f"Analysis RMS   = "
            f"{verification['t2m_an_rms']:.6f}"
        )

        print(
            f"Improvement %  = "
            f"{t2m_improvement:.3f}"
        )

        print()
        print("=" * 80)
        print("D2M VERIFICATION")
        print("=" * 80)

        print(
            f"Background RMS = "
            f"{verification['d2m_bg_rms']:.6f}"
        )

        print(
            f"Analysis RMS   = "
            f"{verification['d2m_an_rms']:.6f}"
        )

        print(
            f"Improvement %  = "
            f"{d2m_improvement:.3f}"
        )

        history.append(
            {
                "outer_loop": outer,

                "t2m_background_rms":
                verification["t2m_bg_rms"],

                "t2m_analysis_rms":
                verification["t2m_an_rms"],

                "t2m_improvement_pct":
                t2m_improvement,

                "d2m_background_rms":
                verification["d2m_bg_rms"],

                "d2m_analysis_rms":
                verification["d2m_an_rms"],

                "d2m_improvement_pct":
                d2m_improvement,

                "inner_iterations":
                result.nit,

                "success":
                result.success,
            }
        )

        latent_b = tf.identity(
            latent_a
        )

    pd.DataFrame(
        history
    ).to_csv(
        OUTDIR /
        "outer_loop_history_t2m_d2m.csv",
        index=False,
    )

    print()
    print(
        pd.DataFrame(history)
    )
    
if __name__ == "__main__":
    main()
