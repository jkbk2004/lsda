#!/usr/bin/env python3

from mantari.common import *

from pathlib import Path

import sys
sys.path.insert(0, str(SRC_DIR))

import yaml
import numpy as np
import tensorflow as tf

import resnet

from scipy.optimize import minimize

from mantari.full_latent_forecast_runtime_tf import (
    FullLatentForecastRuntimeTF,
)

from mantari.observation_provider import (
    ObservationProvider,
)

from mantari.station_mapper import (
    build_station_indices,
)

from mantari.fcst_emulator import (
    ForecastEmulator,
)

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


def load_config():

    with open(TEST_CONFIG) as f:
        return yaml.safe_load(f)


def build_operational_input(
    hrrr_npz,
    gfs_npz,
):

    hrrr = np.load(
        hrrr_npz,
        allow_pickle=True,
    )

    gfs = np.load(
        gfs_npz,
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
        (1, nlat, nlon, predicted_channels),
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
    )

    return X.astype(np.float32)

def denormalize_t2m(
    forecast,
):
    """
    Convert normalized HRRRCast T2M
    channel to Kelvin.

    T2M channel = 123
    """

    T2M_MEAN = 288.07220458984375

    T2M_STD = 8.021387

    return (
        forecast[..., 123]
        * T2M_STD
        + T2M_MEAN
    )

def save_outputs(
    cfg,
    latent,
    forecast_b,
    forecast_a,
    obs_set,
    obs_y,
    obs_x,
    y_obs,
    sigma_obs,
    obs_background,
    Hx_final,
    innovation,
):

    outdir = Path(
        cfg["outputs"]["directory"]
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    #
    # Latent
    #

    if cfg["outputs"]["save_latent"]:

        np.save(
            outdir / "latent_analysis.npy",
            latent.numpy(),
        )

    #
    # DA diagnostics
    #

    if cfg["outputs"]["save_analysis_npz"]:

        np.savez_compressed(

            outdir / "analysis_result.npz",

            latent=
                latent.numpy(),

            observations=
                y_obs.numpy(),

            observation_error=
                sigma_obs.numpy(),

            obs_y=
                obs_y.numpy(),

            obs_x=
                obs_x.numpy(),

            station_lat=
                obs_set.latitudes(),

            station_lon=
                obs_set.longitudes(),

            background=
                obs_background.numpy(),

            analysis=
                Hx_final.numpy(),

            innovation=
                innovation.numpy(),
        )

    #
    # Physical meteorological fields
    #

    emulator = ForecastEmulator(
        cfg["hrrr_npz"]
    )

    ds_background = emulator.run(
        forecast_b.numpy()
    )

    ds_analysis = emulator.run(
        forecast_a.numpy()
    )

    if cfg["outputs"]["save_background_netcdf"]:

        ds_background.to_netcdf(
            outdir /
            "background_forecast.nc"
        )

    if cfg["outputs"]["save_analysis_netcdf"]:

        ds_analysis.to_netcdf(
            outdir /
            "analysis_forecast.nc"
        )

    if cfg["outputs"]["save_increment_netcdf"]:

        ds_increment = (
            ds_analysis
            - ds_background
        )

        ds_increment.to_netcdf(
            outdir /
            "analysis_increment.nc"
        )

    print()

    print(
        "output directory:",
        outdir
    )

    print()

    for f in sorted(
        outdir.glob("*")
    ):

        print(
            f.name
        )

def run_lbfgs(
    runtime,
    latent_b,
    state,
    obs_y,
    obs_x,
    y_obs,
    sigma_obs,
    sigma_b,
    max_iters,
):

    latent_shape = latent_b.shape

    x0 = latent_b.numpy().reshape(-1)

    n_obs = int(y_obs.shape[0])

    print()
    print(
        f"Running LS3DVAR with {n_obs} observations"
    )

    def objective(
        flat_latent,
    ):

        latent_current = tf.reshape(

            tf.convert_to_tensor(
                flat_latent,
                dtype=tf.float32,
            ),

            latent_shape,
        )

        with tf.GradientTape() as tape:

            tape.watch(
                latent_current
            )

            forecast = runtime.forecast_only(
                latent_current,
                state,
            )

            #
            # PHYSICAL T2M (Kelvin)
            #

            t2m = denormalize_t2m(
                forecast
            )

            Hx = tf.gather_nd(

                t2m[0],

                tf.stack(
                    [
                        obs_y,
                        obs_x,
                    ],
                    axis=1,
                ),
            )

            innovation = (
                Hx
                - y_obs
            )

            Jb = (

                0.5

                * tf.reduce_sum(

                    (
                        (
                            latent_current
                            - latent_b
                        )

                        / sigma_b

                    ) ** 2
                )
            )

            Jo = (

                0.5

                * tf.reduce_sum(

                    (
                        innovation
                        / sigma_obs
                    ) ** 2
                )
            )

            J = Jb + Jo

        grad = tape.gradient(
            J,
            latent_current,
        )

        grad = tf.reshape(
            grad,
            [-1],
        ).numpy()

        innov_rms = tf.sqrt(
            tf.reduce_mean(
                innovation ** 2
            )
        )

        print(
            f"J={float(J):.6f}",
            f"Jb={float(Jb):.6f}",
            f"Jo={float(Jo):.6f}",
            f"innov={float(innov_rms):.6f}",
        )

        return (
            float(J),
            grad,
        )

    result = minimize(

        objective,

        x0,

        method="L-BFGS-B",

        jac=True,

        options={
            "maxiter": max_iters,
            "disp": True,
        },
    )

    latent_analysis = tf.reshape(

        tf.convert_to_tensor(
            result.x,
            dtype=tf.float32,
        ),

        latent_shape,
    )

    return (
        latent_analysis,
        result,
    )

def main():

    print()
    print("=" * 80)
    print("LATENT 3DVAR TEST")
    print("=" * 80)

    cfg = load_config()

    max_iters = cfg["optimizer"]["max_iterations"]

    sigma_b = cfg["ls3dvar"]["sigma_b"]

    minimum_observation_error = (
        cfg["ls3dvar"]["minimum_observation_error"]
    )

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )

    X = build_operational_input(
        cfg["hrrr_npz"],
        cfg["gfs_npz"],
    )

    #
    # Extract latent state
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

    #
    # Background forecast
    #

    forecast_b = runtime.forecast_only(
        latent_b,
        state,
    )

    t2m_b = denormalize_t2m(
        forecast_b
    )

    print()
    print("=" * 80)
    print("PHYSICAL T2M DIAGNOSTICS")
    print("=" * 80)

    print(
        "T2M min:",
        float(
            tf.reduce_min(t2m_b)
        )
    )

    print(
        "T2M max:",
        float(
            tf.reduce_max(t2m_b)
        )
    )

    #
    # Load observations
    #

    provider = ObservationProvider()

    obs_set = provider.from_config(
        cfg
    )

    obs_set.summary()

    obs_y, obs_x = build_station_indices(
        obs_set,
        cfg["hrrr_npz"],
    )

    obs_y = tf.constant(
        obs_y,
        dtype=tf.int32,
    )

    obs_x = tf.constant(
        obs_x,
        dtype=tf.int32,
    )

    y_obs = tf.constant(
        obs_set.values(),
        dtype=tf.float32,
    )

    sigma_obs = np.maximum(
        obs_set.errors(),
        minimum_observation_error,
    )

    sigma_obs = tf.constant(
        sigma_obs,
        dtype=tf.float32,
    )

    print()

    print(
        "n_obs:",
        len(
            obs_set.observations
        )
    )

    print(
        "obs min:",
        float(
            tf.reduce_min(
                y_obs
            )
        )
    )

    print(
        "obs max:",
        float(
            tf.reduce_max(
                y_obs
            )
        )
    )

    #
    # Observation operator
    #

    obs_background = tf.gather_nd(

        t2m_b[0],

        tf.stack(
            [
                obs_y,
                obs_x,
            ],
            axis=1,
        ),
    )

    innovation_b = (
        obs_background
        - y_obs
    )

    background_rms = tf.sqrt(
        tf.reduce_mean(
            innovation_b ** 2
        )
    )

    Jo_background = (
        0.5
        * tf.reduce_sum(
            (
                innovation_b
                / sigma_obs
            ) ** 2
        )
    )

    print()
    print("=" * 80)
    print("OBSERVATION OPERATOR")
    print("=" * 80)

    print(
        "Initial RMS:",
        float(background_rms)
    )

    print(
        "Initial Jo:",
        float(Jo_background)
    )

    #
    # Optimization
    #

    print()
    print("=" * 80)
    print("RUNNING L-BFGS")
    print("=" * 80)

    latent, results = run_lbfgs(

        runtime=runtime,

        latent_b=latent_b,

        state=state,

        obs_y=obs_y,

        obs_x=obs_x,

        y_obs=y_obs,

        sigma_obs=sigma_obs,

        sigma_b=sigma_b,

        max_iters=max_iters,
    )

    print()
    print("=" * 80)
    print("L-BFGS COMPLETE")
    print("=" * 80)

    print(
        "success:",
        results.success,
    )

    print(
        "message:",
        results.message,
    )

    print(
        "iterations:",
        results.nit,
    )

    print(
        "objective:",
        results.fun,
    )

    #
    # Analysis forecast
    #

    forecast_a = runtime.forecast_only(
        latent,
        state,
    )

    t2m_a = denormalize_t2m(
        forecast_a
    )

    Hx_final = tf.gather_nd(

        t2m_a[0],

        tf.stack(
            [
                obs_y,
                obs_x,
            ],
            axis=1,
        ),
    )

    innovation = (
        Hx_final
        - y_obs
    )

    analysis_rms = tf.sqrt(
        tf.reduce_mean(
            innovation ** 2
        )
    )

    Jo_final = (
        0.5
        * tf.reduce_sum(
            (
                innovation
                / sigma_obs
            ) ** 2
        )
    )

    print()
    print("=" * 80)
    print("FINAL DIAGNOSTICS")
    print("=" * 80)

    print(
        "Background RMS:",
        float(background_rms)
    )

    print(
        "Analysis RMS:",
        float(analysis_rms)
    )

    print(
        "Final Jo:",
        float(Jo_final)
    )

    dz = latent - latent_b

    dz_rms = tf.sqrt(
        tf.reduce_mean(
            dz ** 2
        )
    )

    dz_max = tf.reduce_max(
        tf.abs(dz)
    )

    print()

    print(
        "latent increment rms:",
        float(dz_rms)
    )

    print(
        "latent increment max:",
        float(dz_max)
    )

    #
    # Output directory
    #

    outdir = Path(
        cfg["outputs"]["directory"]
    )

    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    #
    # Save latent
    #

    if cfg["outputs"]["save_latent"]:

        np.save(
            outdir / "latent_analysis.npy",
            latent.numpy(),
        )

    #
    # Save DA diagnostics
    #

    if cfg["outputs"]["save_analysis_npz"]:

        np.savez_compressed(

            outdir / "analysis_result.npz",

            latent=latent.numpy(),

            observations=y_obs.numpy(),

            observation_error=sigma_obs.numpy(),

            obs_y=obs_y.numpy(),

            obs_x=obs_x.numpy(),

            station_lat=obs_set.latitudes(),

            station_lon=obs_set.longitudes(),

            background=obs_background.numpy(),

            analysis=Hx_final.numpy(),

            innovation=innovation.numpy(),
        )

    #
    # Save physical forecasts
    #

    emulator = ForecastEmulator(
        cfg["hrrr_npz"]
    )

    ds_background = emulator.run(
        forecast_b.numpy()
    )

    ds_analysis = emulator.run(
        forecast_a.numpy()
    )

    if cfg["outputs"]["save_background_netcdf"]:

        ds_background.to_netcdf(
            outdir /
            "background_forecast.nc"
        )

    if cfg["outputs"]["save_analysis_netcdf"]:

        ds_analysis.to_netcdf(
            outdir /
            "ysis_forecast.nc"
        )

    if cfg["outputs"]["save_increment_netcdf"]:

        ds_increment = (
            ds_analysis
            - ds_background
        )

        ds_increment.to_netcdf(
            outdir /
            "analysis_increment.nc"
        )

    print()
    print("=" * 80)
    print("OUTPUT FILES")
    print("=" * 80)

    for f in sorted(
        outdir.glob("*")
    ):
        print(
            f.name
        )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)
                      
if __name__ == "__main__":
    main()
