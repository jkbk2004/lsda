from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

from mantari.forecast_cycle import (
    ForecastCycle,
)


def run():

    cycle = ForecastCycle(
        {
            "lead_hour": 3,

            "forecast_engine": {

                "type":
                    "hrrrcast",

                "use_diffusion":
                    True,

                "member":
                    0,
            }
        }
    )

    assert (
        cycle.lead_hour
        == 3
    )

    cycle.summary()

    print(
        "PASS forecast cycle"
    )


if __name__ == "__main__":
    run()
