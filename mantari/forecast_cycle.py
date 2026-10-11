from pathlib import Path
import yaml

from mantari.forecast_engine import (
    ForecastEngine,
)


class ForecastCycle:
    """
    High-level Mantari forecast cycle.

    Analysis NPZ
          ↓
    Forecast Engine
          ↓
    Forecast NetCDF
    """

    def __init__(
        self,
        config,
    ):

        if isinstance(
            config,
            (str, Path),
        ):

            with open(config) as f:

                self.config = (
                    yaml.safe_load(f)
                )

        else:

            self.config = config

        self.engine = (
            ForecastEngine()
        )

    # =================================================
    # PROPERTIES
    # =================================================

    @property
    def lead_hour(self):

        return int(
            self.config.get(
                "lead_hour",
                3,
            )
        )

    @property
    def forecast_cfg(self):

        return self.config.get(
            "forecast_engine",
            {},
        )

    # =================================================
    # RUN
    # =================================================

    def run(

        self,

        init_time,

        base_dir,

        output_dir,

    ):

        member = str(

            self.forecast_cfg.get(
                "member",
                0,
            )
        )

        return self.engine.run_fcst(

            init_time=
                init_time,

            lead_hours=
                self.lead_hour,

            base_dir=
                str(base_dir),

            output_dir=
                str(output_dir),

            members=
                member,

            batch_size=1,

            no_diffusion=
                not self.forecast_cfg.get(
                    "use_diffusion",
                    True,
                ),
        )

    # =================================================
    # SUMMARY
    # =================================================

    def summary(self):

        print()
        print("=" * 80)
        print("FORECAST CYCLE")
        print("=" * 80)

        print(
            "lead_hour:",
            self.lead_hour,
        )

        print(
            "forecast_engine:",
            self.forecast_cfg.get(
                "type",
                "hrrrcast",
            ),
        )

        print(
            "diffusion:",
            self.forecast_cfg.get(
                "use_diffusion",
                True,
            ),
        )

        print(
            "member:",
            self.forecast_cfg.get(
                "member",
                0,
            ),
        )
