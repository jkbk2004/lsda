from mantari.common import *
from mantari.fcst_emulator import (
    ForecastEmulator,
)

import yaml
import numpy as np

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

forecast = np.load(
    LSDA_DIR
    / "decoder_submodel_forecast.npy"
)

forecast = forecast[
    :,
    :267,
    :247,
    :
]

emulator = ForecastEmulator(
    cfg["hrrr_npz"]
)

ds = emulator.run(
    forecast
)

print(ds)

for v in [
    "T2M",
    "D2M",
    "CAPE",
    "CIN",
]:
    print(
        v,
        ds[v].shape,
        float(ds[v].mean()),
    )
