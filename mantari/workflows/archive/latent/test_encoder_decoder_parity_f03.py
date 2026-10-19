#!/usr/bin/env python3

from pathlib import Path
import sys

import yaml
import numpy as np
import tensorflow as tf
import pandas as pd
import xarray as xr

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

# =====================================================
# HELPERS
# =====================================================

def rmse(a, b):

    return float(
        np.sqrt(
            np.mean(
                (a - b) ** 2
            )
        )
    )


def mae(a, b):

    return float(
        np.mean(
            np.abs(a - b)
        )
    )


def bias(a, b):

    return float(
        np.mean(
            a - b
        )
    )


def corr(a, b):

    return float(
        np.corrcoef(
            a.ravel(),
            b.ravel(),
        )[0, 1]
    )


# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

OUTDIR = Path(
    cfg["outputs"]["directory"]
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

# =====================================================
# MODEL
# =====================================================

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

# =====================================================
# INPUTS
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
)

# =====================================================
# ORIGINAL STATE
# =====================================================

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

truth = X[
    ...,
    :predicted_channels
]

# =====================================================
# ENCODE
# =====================================================

latent_b, state = extract_latent(
    model,
    X,
)

# =====================================================
# DECODE
# =====================================================

runtime = FullLatentForecastRuntimeTF(
    model
)

reconstructed = runtime.forecast_only(
    latent_b,
    state,
).numpy()

# =====================================================
# GLOBAL PARITY
# =====================================================

parity_rmse = rmse(
    reconstructed,
    truth,
)

parity_mae = mae(
    reconstructed,
    truth,
)

parity_bias = bias(
    reconstructed,
    truth,
)

parity_corr = corr(
    reconstructed,
    truth,
)

print()
print("=" * 80)
print("ENCODER / DECODER PARITY")
print("=" * 80)

print(
    "RMSE:",
    parity_rmse,
)

print(
    "MAE:",
    parity_mae,
)

print(
    "BIAS:",
    parity_bias,
)

print(
    "CORR:",
    parity_corr,
)

# =====================================================
# EMULATOR
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_recon = emulator.run(
    reconstructed
)

recon_file = (
    OUTDIR /
    "reconstructed_background.nc"
)

ds_recon.to_netcdf(
    recon_file
)

print()
print(
    "saved:",
    recon_file
)

# =====================================================
# OPERATIONAL COMPARISON
# =====================================================

ref_file = (
    Path(
        cfg["operational_reference_dir"]
    )
    /
    "hrrrcast_m00_f03.nc"
)

if ref_file.exists():

    ds_ref = xr.open_dataset(
        ref_file
    )

    print()
    print("=" * 80)
    print("VARIABLE METRICS")
    print("=" * 80)

    rows = []

    for var in [
        "T2M",
        "D2M",
        "MSLMA",
        "CAPE",
    ]:

        if (
            var not in ds_ref
            or var not in ds_recon
        ):
            continue

        ref = np.asarray(
            ds_ref[var]
        )

        rec = np.asarray(
            ds_recon[var]
        )

        rows.append(
            {
                "variable": var,
                "rmse": rmse(
                    rec,
                    ref
                ),
                "mae": mae(
                    rec,
                    ref,
                ),
                "bias": bias(
                    rec,
                    ref,
                ),
                "corr": corr(
                    rec,
                    ref,
                ),
            }
        )

    metrics = pd.DataFrame(
        rows
    )

    print(metrics)

    metrics.to_csv(
        OUTDIR /
        "encoder_decoder_parity_metrics.csv",
        index=False,
    )

# =====================================================
# SAVE RAW TENSORS
# =====================================================

np.save(
    OUTDIR /
    "encoder_decoder_reconstruction.npy",
    reconstructed,
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
