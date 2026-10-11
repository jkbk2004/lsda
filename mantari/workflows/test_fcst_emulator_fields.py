from mantari.common import *
from mantari.fcst_emulator import ForecastEmulator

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

emu = ForecastEmulator(
    cfg["hrrr_npz"]
)

emu.summary(
    forecast
)

for field in [
    "T2M",
    "D2M",
    "R2M",
    "PWAT",
    "CAPE",
    "CIN",
]:
    print()
    print(
        field,
        emu.stats(
            forecast,
            field,
        )
    )
