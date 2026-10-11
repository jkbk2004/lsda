#!/usr/bin/env python3

from mantari.forecast_cycle import (
    ForecastCycle,
)

from mantari.common import *

import yaml


def main():

    with open(TEST_CONFIG) as f:

        cfg = yaml.safe_load(f)

    cycle = ForecastCycle(
        cfg
    )

    cycle.summary()

    cycle.run(

        init_time=
            "2026-08-11T00",

        base_dir=
            "/home/jonggyunkim/runs/s3/HRRRCast-live/subrun.ref",

        output_dir=
            str(EXPERIMENTS_DIR),
    )


if __name__ == "__main__":
    main()
