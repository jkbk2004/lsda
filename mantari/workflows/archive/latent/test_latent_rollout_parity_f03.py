#!/usr/bin/env python3

from pathlib import Path
import sys

import yaml
import numpy as np
import pandas as pd
import tensorflow as tf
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

from mantari.forecast_state_tf import (
    ForecastStateTF,
)

from mantari.input_builder_tf import (
    InputBuilderTF,
)

from mantari.diffusion_runtime_tf import (
    DiffusionRuntimeTF,
)

from mantari.autoregressive_rollout_runtime_tf import (
    AutoRegressiveRolloutRuntimeTF,
)

# =====================================================
# SETTINGS
# =====================================================

LEAD = 3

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

def extract_field(ds, variable, level=None):

    x = ds[variable]

    if "lead_time" in x.dims:
        x = x.isel(lead_time=0)

    if "time" in x.dims:
        x = x.isel(time=0)

    if level is not None and "level" in x.dims:
        x = x.sel(level=level)

    return np.asarray(x).squeeze()


def metrics(a, b):

    diff = a - b

    return {
        "rmse": float(
            np.sqrt(
                np.nanmean(diff ** 2)
            )
        ),
        "mae": float(
            np.nanmean(
                np.abs(diff)
            )
        ),
        "bias": float(
            np.nanmean(diff)
        ),
        "corr": float(
            np.corrcoef(
                a.ravel(),
                b.ravel(),
            )[0, 1]
        ),
    }

# =====================================================
# CONFIG
# =====================================================

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

OUTDIR = Path(
    cfg["outputs"]["directory"]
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
# ENCODE
# =====================================================

latent_b, latent_state = (
    extract_latent(
        model,
        X,
    )
)

print()
print(
    "latent shape:",
    latent_b.shape,
)

# =====================================================
# DECODE
# =====================================================

latent_runtime = (
    FullLatentForecastRuntimeTF(
        model
    )
)

decoded_state = (
    latent_runtime
    .forecast_only(
        latent_b,
        latent_state,
    )
    .numpy()
)

print(
    "decoded state shape:",
    decoded_state.shape,
)

# =====================================================
# BUILD FORECAST STATE
# =====================================================

hrrr_input = hrrr["model_input"]
gfs_input = gfs["model_input"]

predicted_channels = (
    len(hrrr["pl_vars"])
    * len(hrrr["levels"])
    + len(hrrr["sfc_vars"])
)

gfs_channels = (
    gfs_input.shape[-1]
)

static_channels = (
    hrrr_input.shape[-1]
    - predicted_channels
)

static_fields = (
    hrrr_input[
        ...,
        predicted_channels:
    ]
)

forecast_state = ForecastStateTF(

    state_from_hour=tf.convert_to_tensor(
        decoded_state,
        dtype=tf.float32,
    ),

    forcing_input=tf.convert_to_tensor(
        gfs_input,
        dtype=tf.float32,
    ),

    init_datetime=str(
        hrrr["init_datetime"]
    ),

    predicted_channels=
        predicted_channels,

    gfs_channels=
        gfs_channels,

    static_channels=
        static_channels,

    static_fields=
        tf.convert_to_tensor(
            static_fields,
            dtype=tf.float32,
        ),
)

# =====================================================
# RUNTIME
# =====================================================

builder = InputBuilderTF()

diffusion_runtime = (
    DiffusionRuntimeTF(
        predicted_channels=
            predicted_channels,
        gfs_channels=
            gfs_channels,
    )
)

runtime = (
    AutoRegressiveRolloutRuntimeTF(
        model=model,
        input_builder=builder,
        diffusion_runtime=
            diffusion_runtime,
    )
)

# =====================================================
# ROLLOUT
# =====================================================

print()
print("=" * 80)
print("ROLLOUT F03")
print("=" * 80)

f03 = runtime.rollout(
    forecast_state,
    lead_hours=LEAD,
    member=0,
)

# =====================================================
# EMULATOR
# =====================================================

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds_f03 = emulator.run(
    f03.numpy()
)

outfile = (
    OUTDIR /
    "latent_rollout_f03.nc"
)

ds_f03.to_netcdf(
    outfile
)

print()
print(
    "saved:",
    outfile,
)

# =====================================================
# REFERENCE
# =====================================================

reference_file = (
    Path(
        cfg["operational_reference_dir"]
    )
    /
    "hrrrcast_m00_f03.nc"
)

ds_ref = xr.open_dataset(
    reference_file
)

# =====================================================
# METRICS
# =====================================================

rows = []

fields = [
    ("T2M", None),
    ("D2M", None),
    ("MSLMA", None),
    ("CAPE", None),
    ("TMP", 850),
    ("TMP", 700),
    ("TMP", 500),
]

print()
print("=" * 80)
print("LATENT ROLLOUT PARITY")
print("=" * 80)

for variable, level in fields:

    if variable not in ds_ref:
        continue

    if variable not in ds_f03:
        continue

    truth = extract_field(
        ds_ref,
        variable,
        level,
    )

    pred = extract_field(
        ds_f03,
        variable,
        level,
    )

    m = metrics(
        pred,
        truth,
    )

    name = (
        variable
        if level is None
        else f"{variable}{level}"
    )

    print()
    print(name)
    print(
        f"RMSE={m['rmse']:.4f} "
        f"MAE={m['mae']:.4f} "
        f"BIAS={m['bias']:.4f} "
        f"CORR={m['corr']:.4f}"
    )

    rows.append(
        {
            "variable": name,
            **m,
        }
    )

# =====================================================
# SAVE CSV
# =====================================================

df = pd.DataFrame(
    rows
)

csv_file = (
    OUTDIR /
    "latent_rollout_parity_f03.csv"
)

df.to_csv(
    csv_file,
    index=False,
)

print()
print(
    "saved:",
    csv_file,
)

print()
print("=" * 80)
print("DONE")
print("=" * 80)
