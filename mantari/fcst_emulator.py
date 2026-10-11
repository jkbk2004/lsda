import sys

from mantari.common import *

sys.path.insert(
    0,
    str(SRC_DIR),
)

import numpy as np
import xarray as xr

from mantari.normalization import (
    ForecastNormalizer,
)

from mantari.postprocess import (
    apply_inverse_transforms,
)

from mantari.diagnostics import (
    compute_diagnostics,
)


class ForecastEmulator:

    def __init__(
        self,
        npz_file,
    ):

        self.npz = np.load(
            npz_file,
            allow_pickle=True,
        )

        self.normalizer = (
            ForecastNormalizer()
        )

        self.pl_vars = list(
            self.npz["pl_vars"]
        )

        self.sfc_vars = list(
            self.npz["sfc_vars"]
        )

        self.levels = np.asarray(
            self.npz["levels"],
            dtype=np.int32,
        )

        self.lats = self.npz["lats"]
        self.lons = self.npz["lons"]

    # =================================================
    # DATASET CONSTRUCTION
    # =================================================

    def create_xarray_dataset(
        self,
        forecast_denorm,
    ):

        data_vars = {}

        channel = 0

        #
        # pressure-level variables
        #

        for var in self.pl_vars:

            nlev = len(
                self.levels
            )

            arr = np.transpose(
                forecast_denorm[
                    0,
                    :,
                    :,
                    channel:channel+nlev
                ],
                (2, 0, 1),
            )

            data_vars[
                str(var)
            ] = xr.DataArray(
                arr,
                dims=[
                    "level",
                    "latitude",
                    "longitude",
                ],
                coords={
                    "level":
                        self.levels,
                },
            )

            channel += nlev

        #
        # surface variables
        #

        for var in self.sfc_vars:

            arr = forecast_denorm[
                0,
                :,
                :,
                channel,
            ]

            data_vars[
                str(var)
            ] = xr.DataArray(
                arr,
                dims=[
                    "latitude",
                    "longitude",
                ],
            )

            channel += 1

        ds = xr.Dataset(
            data_vars
        )

        #
        # constants required by diagnostics
        #

        if "OROG_raw" in self.npz:

            ds["OROG"] = xr.DataArray(
                self.npz["OROG_raw"],
                dims=[
                    "latitude",
                    "longitude",
                ],
            )

        if "LAND_raw" in self.npz:

            ds["LAND"] = xr.DataArray(
                self.npz["LAND_raw"],
                dims=[
                    "latitude",
                    "longitude",
                ],
            )

        return ds

    # =================================================
    # OPERATIONAL PIPELINE
    # =================================================

    def run(
        self,
        forecast_norm,
    ):

        #
        # 1.
        # network output
        # ->
        # physical units
        #

        forecast_denorm = (
            self.normalizer.denormalize(
                forecast_norm,
                self.pl_vars,
                self.sfc_vars,
                self.levels,
            )
        )

        #
        # 2.
        # create fields
        #

        ds = self.create_xarray_dataset(
            forecast_denorm
        )

        #
        # 3.
        # inverse transforms
        #

        ds = apply_inverse_transforms(
            ds
        )

        #
        # 4.
        # diagnostics
        #

        ds = compute_diagnostics(
            ds
        )

        return ds

    # =================================================
    # QUICK ACCESSORS
    # =================================================

    def field(
        self,
        forecast_norm,
        name,
    ):

        ds = self.run(
            forecast_norm
        )

        return np.squeeze(
            np.asarray(
                ds[name]
            )
        )

    def stats(
        self,
        forecast_norm,
        name,
    ):

        field = self.field(
            forecast_norm,
            name,
        )

        return {

            "shape":
                field.shape,

            "mean":
                float(
                    field.mean()
                ),

            "std":
                float(
                    field.std()
                ),

            "min":
                float(
                    field.min()
                ),

            "max":
                float(
                    field.max()
                ),
        }

    # =================================================
    # DIAGNOSTIC REPORT
    # =================================================

    def summary(
        self,
        forecast_norm,
    ):

        ds = self.run(
            forecast_norm
        )

        print()
        print("=" * 80)
        print("FORECAST EMULATOR")
        print("=" * 80)

        print(ds)

        print()
        print("Available fields:")

        for key in ds.data_vars:

            print(
                " ",
                key
            )

    # =================================================
    # QUICK PLOT
    # =================================================

    def plot(
        self,
        forecast_norm,
        field_name,
        outfile=None,
    ):

        import matplotlib.pyplot as plt

        field = self.field(
            forecast_norm,
            field_name,
        )

        plt.figure(
            figsize=(8, 6)
        )

        plt.imshow(
            field,
            origin="lower",
        )

        plt.title(
            field_name
        )

        plt.colorbar()

        plt.tight_layout()

        if outfile is not None:

            plt.savefig(
                outfile,
                dpi=150,
            )

            plt.close()

        else:

            plt.show()
