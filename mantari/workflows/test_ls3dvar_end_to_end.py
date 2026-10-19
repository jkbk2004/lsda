#!/usr/bin/env python3

from pathlib import Path
import sys

import yaml
import numpy as np
import pandas as pd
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

from mantari.ls3dvar.diagnostics import (
    summarize_innovations,
)

from mantari.ls3dvar.output_writer import (
    save_latents,
    save_lbfgs_history,
    save_innovation_diagnostics,
)

from mantari.full_latent_forecast_runtime_tf import (
    FullLatentForecastRuntimeTF,
)

from mantari.fcst_emulator import (
    ForecastEmulator,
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


def main():

    # =================================================
    # CONFIG
    # =================================================

    with open(TEST_CONFIG) as f:
        cfg = yaml.safe_load(f)

    outdir = Path(
        cfg["outputs"]["directory"]
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =================================================
    # MODEL
    # =================================================

    print()
    print("=" * 80)
    print("LOADING MODEL")
    print("=" * 80)

    model = tf.keras.models.load_model(
        cfg["forecast_engine"]["model_path"],
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )

    print("MODEL LOADED")

    # =================================================
    # INPUTS
    # =================================================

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
        "operational input shape:",
        X.shape,
    )

    # =================================================
    # LATENT EXTRACTION
    # =================================================

    latent_b, state = extract_latent(
        model,
        X,
    )

    print(
        "latent shape:",
        latent_b.shape,
    )

    runtime = FullLatentForecastRuntimeTF(
        model
    )

    # =================================================
    # BACKGROUND FORECAST
    # =================================================

    forecast_b = runtime.forecast_only(
        latent_b,
        state,
    )

    # =================================================
    # OBSERVATIONS
    # =================================================

    obs_set, obs_y, obs_x = (
        load_observations(cfg)
    )

    print()
    print("=" * 80)
    print("OBSERVATION SUMMARY")
    print("=" * 80)

    obs_set.summary()

    provider_counts = {}

    for obs in obs_set.observations:

        provider_counts[obs.source] = (
            provider_counts.get(
                obs.source,
                0,
            )
            + 1
        )

    print()
    print("PROVIDER COUNTS")

    for source, count in sorted(
        provider_counts.items()
    ):
        print(
            f"{source:12s} {count}"
        )

    # save observation list
    pd.DataFrame(
        [
            {
                "station": obs.station,
                "source": obs.source,
                "lat": obs.lat,
                "lon": obs.lon,
                "value": obs.value,
                "error": obs.error,
            }
            for obs in obs_set.observations
        ]
    ).to_csv(
        outdir / "observations.csv",
        index=False,
    )

    y_obs = tf.constant(
        obs_set.values(),
        dtype=tf.float32,
    )

    sigma_obs = tf.constant(
        np.maximum(
            obs_set.errors(),
            cfg["ls3dvar"][
                "minimum_observation_error"
            ],
        ),
        dtype=tf.float32,
    )

    # =================================================
    # BACKGROUND INNOVATION
    # =================================================

    Hx_b = t2m_observation_operator(
        forecast_b,
        obs_y,
        obs_x,
    )

    innovation_b = (
        Hx_b - y_obs
    )

    background_rms = float(
        tf.sqrt(
            tf.reduce_mean(
                innovation_b ** 2
            )
        )
    )

    print()
    print(
        "Background RMS:",
        background_rms,
    )

    # =================================================
    # LS3DVAR
    # =================================================

    solver = LS3DVARSolver(
        runtime
    )

    latent_a, result, history = (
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
            max_iters=cfg["optimizer"]["max_iterations"],
        )
    )

    # =================================================
    # ANALYSIS FORECAST
    # =================================================

    forecast_a = runtime.forecast_only(
        latent_a,
        state,
    )

    Hx_a = t2m_observation_operator(
        forecast_a,
        obs_y,
        obs_x,
    )

    innovation_a = (
        Hx_a - y_obs
    )

    # =================================================
    # DIAGNOSTICS
    # =================================================

    diag = summarize_innovations(
        innovation_b,
        innovation_a,
    )

    save_latents(
        outdir,
        latent_b.numpy(),
        latent_a.numpy(),
    )

    save_lbfgs_history(
        outdir,
        history,
    )

    save_innovation_diagnostics(
        outdir,
        obs_set,
        y_obs.numpy(),
        Hx_b.numpy(),
        Hx_a.numpy(),
    )

    # =================================================
    # SAVE FORECAST TENSORS
    # =================================================

    np.save(
        outdir / "forecast_background.npy",
        forecast_b.numpy(),
    )

    np.save(
        outdir / "forecast_analysis.npy",
        forecast_a.numpy(),
    )

    # =================================================
    # NETCDF PRODUCTS
    # =================================================

    emulator = ForecastEmulator(
        cfg["hrrr_npz"]
    )

    ds_background = emulator.run(
        forecast_b.numpy()
    )

    ds_analysis = emulator.run(
        forecast_a.numpy()
    )

    ds_background.to_netcdf(
        outdir /
        "background_forecast.nc"
    )

    ds_analysis.to_netcdf(
        outdir /
        "analysis_forecast.nc"
    )

    (
        ds_analysis
        - ds_background
    ).to_netcdf(
        outdir /
        "analysis_increment.nc"
    )

    # =================================================
    # RESULTS
    # =================================================

    print()
    print("=" * 80)
    print("OPTIMIZER")
    print("=" * 80)

    print(
        "success:",
        result.success,
    )

    print(
        "message:",
        result.message,
    )

    print(
        "iterations:",
        result.nit,
    )

    print(
        "final objective:",
        result.fun,
    )

    print()
    print("=" * 80)
    print("FORECAST IMPACT")
    print("=" * 80)

    print(
        "Background RMS:",
        diag["background_rms"],
    )

    print(
        "Analysis RMS:",
        diag["analysis_rms"],
    )

    print(
        "Background MAE:",
        diag["background_mae"],
    )

    print(
        "Analysis MAE:",
        diag["analysis_mae"],
    )

    print(
        "Background Bias:",
        diag["background_bias"],
    )

    print(
        "Analysis Bias:",
        diag["analysis_bias"],
    )

    print(
        "Improvement (%):",
        diag["improvement_pct"],
    )

    print()
    print("=" * 80)
    print("OUTPUT FILES")
    print("=" * 80)

    for f in sorted(
        outdir.glob("*")
    ):
        print(f.name)

    assert (
        diag["analysis_rms"]
        <
        diag["background_rms"]
    ), (
        "Analysis failed to improve RMS"
    )

    print()
    print("=" * 80)
    print("PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()
