import numpy as np
import xarray as xr

from mantari.common import *


class ForecastNormalizer:

    def __init__(self):

        stats_file = (
            REPO_ROOT
            / "net-diffusion"
            / "normalize-stats.nc"
        )

        self.stats = xr.open_dataset(
            stats_file
        )

    # -------------------------------------------------
    # Build channel vectors
    # -------------------------------------------------

    def build_channel_stats(
        self,
        pl_vars,
        sfc_vars,
        levels,
    ):

        means = []
        stds = []

        for var in pl_vars:

            stats = self.stats[var].values

            for i in range(
                len(levels)
            ):
                means.append(
                    float(stats[0, i])
                )
                stds.append(
                    float(stats[1, i])
                )

        for var in sfc_vars:

            stats = self.stats[var].values

            means.append(
                float(stats[0])
            )

            stds.append(
                float(stats[1])
            )

        return (
            np.array(
                means,
                dtype=np.float32,
            ),
            np.array(
                stds,
                dtype=np.float32,
            ),
        )

    # -------------------------------------------------
    # Normalize
    # -------------------------------------------------

    def normalize(
        self,
        forecast,
        pl_vars,
        sfc_vars,
        levels,
    ):

        means, stds = self.build_channel_stats(
            pl_vars,
            sfc_vars,
            levels,
        )

        c = forecast.shape[-1]

        means = means[:c]
        stds = stds[:c]

        return (
            forecast
            - means[
                None,
                None,
                None,
                :
            ]
        ) / stds[
            None,
            None,
            None,
            :
        ]

    # -------------------------------------------------
    # Denormalize
    # -------------------------------------------------

    def denormalize(
        self,
        forecast,
        pl_vars,
        sfc_vars,
        levels,
    ):

        means, stds = self.build_channel_stats(
            pl_vars,
            sfc_vars,
            levels,
        )

        c = forecast.shape[-1]

        means = means[:c]
        stds = stds[:c]

        return (
            forecast
            * stds[
                None,
                None,
                None,
                :
            ]
            + means[
                None,
                None,
                None,
                :
            ]
        )

    # -------------------------------------------------
    # Single variable stats helper
    # -------------------------------------------------

    def get_surface_stats(
        self,
        variable,
    ):

        stats = self.stats[
            variable
        ].values

        return (
            float(stats[0]),
            float(stats[1]),
        )
