#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

import yaml
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

import fcst

from fcst import (
    PreprocessedDataLoader,
    WeatherForecaster,
)

from utils import setup_logging

import resnet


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
# MODEL WRAPPER
# =====================================================

class SimpleForecastModel:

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

ROLLOUT_HOURS = 3


def load_config():

    with open(TEST_CONFIG, "r") as f:
        return yaml.safe_load(f)


# =====================================================
# PLOT
# =====================================================

def plot_field(ds, field_name, hour):

    if field_name not in ds:
        return

    arr = np.squeeze(
        np.asarray(
            ds[field_name]
        )
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.imshow(
        arr,
        origin="lower",
    )

    plt.title(
        f"{field_name} f{hour:02d}"
    )

    plt.colorbar()

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        / f"{field_name.lower()}_f{hour:02d}.png"
    )

    plt.savefig(
        outfile,
        dpi=150,
    )

    plt.close()

    print(
        outfile
    )


# =====================================================
# MAIN
# =====================================================

def main():

    ensure_dirs()

    fcst.logger = setup_logging(
        "INFO"
    )

    cfg = load_config()

    hrrr_npz = cfg["hrrr_npz"]
    gfs_npz = cfg["gfs_npz"]

    print()
    print("=" * 80)
    print("STANDALONE ROLLOUT")
    print("=" * 80)

    print()
    print("HRRR:", hrrr_npz)
    print("GFS :", gfs_npz)

    # -------------------------------------------------
    # Load NPZ
    # -------------------------------------------------

    loader_hrrr = (
        PreprocessedDataLoader(
            hrrr_npz
        )
    )

    loader_gfs = (
        PreprocessedDataLoader(
            gfs_npz
        )
    )

    model_input_hrrr = (
        loader_hrrr.get_model_input()
    )

    model_input_gfs = (
        loader_gfs.get_model_input()
    )

    # -------------------------------------------------
    # Metadata
    # -------------------------------------------------

    pl_vars = (
        loader_hrrr.metadata[
            "pl_vars"
        ]
    )

    sfc_vars = (
        loader_hrrr.metadata[
            "sfc_vars"
        ]
    )

    levels = (
        loader_hrrr.metadata[
            "levels"
        ]
    )

    predicted_channels = (
        len(pl_vars)
        * len(levels)
        + len(sfc_vars)
    )

    gfs_channels = (
        model_input_gfs.shape[-1]
    )

    static_channels = max(
        model_input_hrrr.shape[-1]
        - predicted_channels,
        0,
    )

    nlat = model_input_hrrr.shape[1]
    nlon = model_input_hrrr.shape[2]

    # -------------------------------------------------
    # Build exact model_input
    # -------------------------------------------------

    rand_channel = np.ones(
        (
            1,
            nlat,
            nlon,
            predicted_channels,
        ),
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
                :, :, :,
                predicted_channels:
            ],

            date_channel,
            step_channel,
            lead_channel,
        ],

        axis=-1,
    ).astype(np.float32)

    print()
    print(
        "Input:",
        X.shape
    )

    # -------------------------------------------------
    # Load model
    # -------------------------------------------------

    print()
    print("Loading model...")

    keras_model = (
        tf.keras.models.load_model(

            str(MODEL_PATH),

            custom_objects=
                CUSTOM_OBJECTS,

            compile=False,

            safe_mode=False,
        )
    )

    model = SimpleForecastModel(
        keras_model
    )

    print("SUCCESS")

    # -------------------------------------------------
    # Forecaster
    # -------------------------------------------------

    forecaster = WeatherForecaster(

        loader_hrrr,

        loader_gfs,

        num_members=1,

        members=[0],

        batch_size=1,

        use_diffusion=True,

        lead_hours=ROLLOUT_HOURS,

        predicted_channels=
            predicted_channels,

        gfs_channels=
            gfs_channels,

        static_channels=
            static_channels,
    )

    # -------------------------------------------------
    # Rollout
    # -------------------------------------------------

    init_dt = (
        loader_hrrr.get_init_datetime()
    )

    lats = (
        loader_hrrr.data["lats"]
    )

    lons = (
        loader_hrrr.data["lons"]
    )

    for hour in range(
        1,
        ROLLOUT_HOURS + 1,
    ):

        print()
        print(
            "=" * 80
        )
        print(
            f"HOUR {hour}"
        )
        print(
            "=" * 80
        )

        forecast_norm = (
            forecaster.predict(
                model,
                X,
                members=[0],
                hour=hour,
            )
        )

        forecast_norm = (
            forecast_norm.numpy()
        )

        ds = (
            forecaster.build_single_hour_dataset(

                init_dt,

                hour,

                lats,

                lons,

                forecast_norm,
            )
        )

        outfile = (
            EXPERIMENTS_DIR
            / f"standalone_f{hour:02d}.nc"
        )

        ds.to_netcdf(
            outfile
        )

        print(
            "wrote:",
            outfile
        )

        for field in [

            "T2M",
            "D2M",
            "R2M",
            "PWAT",
            "CAPE",
            "CIN",
        ]:

            plot_field(
                ds,
                field,
                hour,
            )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
