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

from mantari.ls3dvar.objective_t2m_d2m_ps import (
    compute_cost_t2m_d2m_ps,
)

from mantari.ls3dvar.solver_t2m_d2m_ps import (
    LS3DVARSolver,
)

from mantari.full_latent_forecast_runtime_tf import (
    FullLatentForecastRuntimeTF,
)

from mantari.observations import (
    SurfaceObservationSet,
)

from mantari.station_mapper import (
    build_station_indices,
)

from mantari.ls3dvar.diagnostics import (
    plot_convergence,
)

OUTER_LOOPS = 2
INNER_MAXITER = 40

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

def evaluate_t2m_d2m(
    forecast_b,
    forecast_a,
    obs,
    t2m_y_obs,
    d2m_y_obs,
):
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

    return {
        "t2m_bg_rms": rms(
            (hofx_t2m_b - t2m_y_obs).numpy()
        ),
        "t2m_an_rms": rms(
            (hofx_t2m_a - t2m_y_obs).numpy()
        ),
        "d2m_bg_rms": rms(
            (hofx_d2m_b - d2m_y_obs).numpy()
        ),
        "d2m_an_rms": rms(
            (hofx_d2m_a - d2m_y_obs).numpy()
        ),
    }


def evaluate_pressure(
    forecast_b,
    forecast_a,
    obs,
    ps_y_obs,
):
    hofx_ps_b = pres_observation_operator(
        tf.convert_to_tensor(
            forecast_b,
            dtype=tf.float32,
        ),
        obs["ps_y"],
        obs["ps_x"],
    )

    hofx_ps_a = pres_observation_operator(
        tf.convert_to_tensor(
            forecast_a,
            dtype=tf.float32,
        ),
        obs["ps_y"],
        obs["ps_x"],
    )

    return {
        "ps_bg_rms": rms(
            (hofx_ps_b - ps_y_obs).numpy()
        ),
        "ps_an_rms": rms(
            (hofx_ps_a - ps_y_obs).numpy()
        ),
    }

def main():

    with open(TEST_CONFIG) as f:
        cfg = yaml.safe_load(f)

    OUTDIR = Path(
        cfg["outputs"]["directory"]
    )

    obs_err_cfg = cfg["ls3dvar"][
        "observation_errors"
    ]

    X = build_operational_input(
        np.load(
            cfg["hrrr_npz"],
            allow_pickle=True,
        ),
        np.load(
            cfg["gfs_npz"],
            allow_pickle=True,
        ),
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

    #
    # Observations
    #
    obs = load_observations(
        cfg
    )

    obs_filter = obs["filter"]

    t2m_obs = obs["t2m_obs"]
    d2m_obs = obs["d2m_obs"]
    ps_obs = obs["ps_obs"]

    print()
    print("=" * 80)
    print("OBSERVATION COUNTS")
    print("=" * 80)

    print(
        "T2M observations:",
        len(t2m_obs)
    )

    print(
        "D2M observations:",
        len(d2m_obs)
    )

    print(
        "PS observations:",
        len(ps_obs)
    )

    #
    # Observation vectors
    #
    t2m_y_obs = tf.constant(
        np.array(
            [
                o.value
                for o in t2m_obs
            ],
            dtype=np.float32,
        )
    )

    d2m_y_obs = tf.constant(
        np.array(
            [
                o.value
                for o in d2m_obs
            ],
            dtype=np.float32,
        )
    )

    ps_y_obs = tf.constant(
        np.array(
            [
                o.value
                for o in ps_obs
            ],
            dtype=np.float32,
        )
    )

    #
    # Observation errors
    #
    t2m_sigma_obs = tf.constant(
        np.full(
            len(t2m_obs),
            obs_err_cfg[
                "airTemperatureAt2M"
            ],
            dtype=np.float32,
        )
    )

    d2m_sigma_obs = tf.constant(
        np.full(
            len(d2m_obs),
            obs_err_cfg[
                "dewPointTemperatureAt2M"
            ],
            dtype=np.float32,
        )
    )

    ps_sigma_obs = tf.constant(
        np.full(
            len(ps_obs),
            obs_err_cfg[
                "stationPressure"
            ],
            dtype=np.float32,
        )
    )

    #
    # Background forecast
    #
    forecast0 = runtime.forecast_only(
        latent_b,
        state,
    )

    #
    # Background innovations
    #
    hofx_t2m = t2m_observation_operator(
        forecast0,
        obs["t2m_y"],
        obs["t2m_x"],
    )

    hofx_d2m = d2m_observation_operator(
        forecast0,
        obs["d2m_y"],
        obs["d2m_x"],
    )

    hofx_ps = pres_observation_operator(
        forecast0,
        obs["ps_y"],
        obs["ps_x"],
    )

    innov_t2m = (
        hofx_t2m.numpy()
        - t2m_y_obs.numpy()
    )

    innov_d2m = (
        hofx_d2m.numpy()
        - d2m_y_obs.numpy()
    )

    innov_ps = (
        hofx_ps.numpy()
        - ps_y_obs.numpy()
    )

    #
    # Diagnostics
    #
    print()
    print("=" * 80)
    print("PRESSURE CHECK")
    print("=" * 80)

    print(
        "min =",
        float(tf.reduce_min(hofx_ps))
    )

    print(
        "max =",
        float(tf.reduce_max(hofx_ps))
    )

    print(
        "mean =",
        float(tf.reduce_mean(hofx_ps))
    )

    print()
    print("=" * 80)
    print("T2M INNOVATION DIAGNOSTICS")
    print("=" * 80)

    print(
        obs_filter.innovation_stats(
            innov_t2m
        )
    )

    print()
    print("=" * 80)
    print("D2M INNOVATION DIAGNOSTICS")
    print("=" * 80)

    print(
        obs_filter.innovation_stats(
            innov_d2m
        )
    )

    print()
    print("=" * 80)
    print("PRESSURE INNOVATION DIAGNOSTICS")
    print("=" * 80)

    print(
        obs_filter.innovation_stats(
            innov_ps
        )
    )

    #
    # Apply innovation-based pressure QC
    #
    if obs_filter.enabled:

        print()
        print(
            "[QC] Observation filter enabled"
        )

        filtered_ps_obs = obs_filter.apply(
            "stationPressure",
            ps_obs,
            innov_ps,
        )

        print(
            "Pressure observations:",
            len(ps_obs),
            "->",
            len(filtered_ps_obs),
        )

        ps_obs = filtered_ps_obs

        filtered_ps_set = SurfaceObservationSet(
            ps_obs
        )

        ps_y, ps_x = build_station_indices(
            filtered_ps_set,
            cfg["hrrr_npz"],
        )

        obs["ps_y"] = tf.constant(
            ps_y,
            dtype=tf.int32,
        )

        obs["ps_x"] = tf.constant(
            ps_x,
            dtype=tf.int32,
        )

        ps_y_obs = tf.constant(
            np.array(
                [
                    o.value
                    for o in ps_obs
                ],
                dtype=np.float32,
            )
        )

        ps_sigma_obs = tf.constant(
            np.full(
                len(ps_obs),
                obs_err_cfg[
                    "stationPressure"
                ],
                dtype=np.float32,
            )
        )

        print(
            "Filtered pressure obs:",
            len(ps_obs),
        )

    #
    # Solver
    #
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
            solver.solve_t2m_d2m_ps(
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

                ps_obs_y=obs["ps_y"],
                ps_obs_x=obs["ps_x"],
                ps_y_obs=ps_y_obs,
                ps_sigma_obs=ps_sigma_obs,

                sigma_b=cfg["ls3dvar"][
                    "sigma_b"
                ],

                t2m_operator=
                t2m_observation_operator,

                d2m_operator=
                d2m_observation_operator,

                pres_operator=
                pres_observation_operator,

                objective_function=
                compute_cost_t2m_d2m_ps,

                max_iters=
                INNER_MAXITER,
            )
        )

        pd.DataFrame(
            inner_history
        ).to_csv(
            OUTDIR /
            f"lbfgs_history_outer_{outer:02d}.csv",
            index=False,
        )

        plot_convergence(
            inner_history,
            OUTDIR,
            outer,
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

        ps_verification = evaluate_pressure(
            forecast_b,
            forecast_a,
            obs,
            ps_y_obs,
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

        ps_improvement = (
            100.0
            * (
                ps_verification["ps_bg_rms"]
                - ps_verification["ps_an_rms"]
            )
            / ps_verification["ps_bg_rms"]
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

        print()
        print("=" * 80)
        print("PRESSURE VERIFICATION")
        print("=" * 80)

        print(
            f"Background RMS = "
            f"{ps_verification['ps_bg_rms']:.6f}"
        )

        print(
            f"Analysis RMS   = "
            f"{ps_verification['ps_an_rms']:.6f}"
        )

        print(
            f"Improvement %  = "
            f"{ps_improvement:.3f}"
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

                "ps_background_rms":
                    ps_verification["ps_bg_rms"],

                "ps_analysis_rms":
                    ps_verification["ps_an_rms"],

                "ps_improvement_pct":
                    ps_improvement,

                "inner_iterations":
                    result.nit,

                "success":
                    result.success,
            }
        )

        latent_b = tf.identity(
            latent_a
        )

    history_df = pd.DataFrame(
        history
    )

    history_df.to_csv(
        OUTDIR /
        "outer_loop_history_t2m_d2m_ps.csv",
        index=False,
    )

    print()
    print(history_df)    
    
if __name__ == "__main__":
    main()
