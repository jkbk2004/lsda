from pathlib import Path
import glob
import json

import numpy as np
import xarray as xr

from mantari.observations import (
    T2MObservation,
    T2MObservationSet,
)


class ObservationProvider:

    # =================================================
    # MANUAL
    # =================================================

    def from_manual(
        self,
        observations,
    ):

        obs = []

        for row in observations:

            obs.append(

                T2MObservation(

                    station=row["station"],

                    lat=row["lat"],

                    lon=row["lon"],

                    value=row["value"],

                    error=row.get(
                        "error",
                        1.0,
                    ),

                    source=row.get(
                        "source",
                        "manual",
                    ),
                )
            )

        return T2MObservationSet(
            obs
        )

    # =================================================
    # JSON
    # =================================================

    def from_json(
        self,
        filename,
    ):

        filename = Path(
            filename
        )

        with open(
            filename,
            "r",
        ) as f:

            data = json.load(f)

        return self.from_manual(
            data
        )

    # =================================================
    # IODA
    # =================================================

    def from_ioda_directory(
        self,
        path,
        source_name,
    ):

        observations = []

        files = sorted(
            glob.glob(
                f"{path}/*.nc4"
            )
        )

        for ncfile in files:

            meta = xr.open_dataset(
                ncfile,
                group="MetaData",
            )

            obsv = xr.open_dataset(
                ncfile,
                group="ObsValue",
            )

            lat = meta[
                "latitude"
            ].values

            lon = meta[
                "longitude"
            ].values

            station = meta[
                "stationIdentification"
            ].values

            value = obsv[
                "airTemperatureAt2M"
            ].values

            try:

                errs = xr.open_dataset(
                    ncfile,
                    group="ObsError",
                )

                if (
                    "airTemperatureAt2M"
                    in errs
                ):

                    error = errs[
                        "airTemperatureAt2M"
                    ].values

                else:

                    error = np.ones_like(
                        value
                    )

                errs.close()

            except Exception:

                error = np.ones_like(
                    value
                )

            good = (

                np.isfinite(
                    value
                )

                &

                np.isfinite(
                    lat
                )

                &

                np.isfinite(
                    lon
                )

                &

                (value > 180.0)

                &

                (value < 340.0)
            )

            for i in np.where(
                good
            )[0]:

                observations.append(

                    T2MObservation(

                        station=str(
                            station[i]
                        ),

                        lat=float(
                            lat[i]
                        ),

                        lon=float(
                            lon[i]
                        ),

                        value=float(
                            value[i]
                        ),

                        error=float(
                            error[i]
                        ),

                        source=source_name,
                    )
                )

            meta.close()
            obsv.close()

        return T2MObservationSet(
            observations
        )

    # =================================================
    # CONFIG
    # =================================================

    def from_config(
        self,
        cfg,
    ):

        obs_cfg = cfg.get(
            "observations",
            {}
        )

        providers = obs_cfg.get(
            "providers",
            []
        )

        observations = []

        for provider in providers:

            obs_set = self.from_ioda_directory(

                provider["path"],

                provider["type"],
            )

            observations.extend(
                obs_set.observations
            )

        return T2MObservationSet(
            observations
        )

    # =================================================
    # VALUES
    # ==========================

    def values(
        self,
        observation_set,
    ):

        return [

            obs.value

            for obs in
            observation_set.observations

        ]

    # =================================================
    # SUMMARY
    # =================================================

    def summary(
        self,
        observation_set,
    ):

        print()
        print("=" * 80)
        print("OBSERVATIONS")
        print("=" * 80)

        print(
            "count:",
            len(
                observation_set.observations
            )
        )

        source_counts = {}

        for obs in (
            observation_set.observations
        ):

            source_counts[
                obs.source
            ] = (
                source_counts.get(
                    obs.source,
                    0,
                )
                + 1
            )

        print()

        for source, count in (
            source_counts.items()
        ):

            print(
                source,
                count,
            )
