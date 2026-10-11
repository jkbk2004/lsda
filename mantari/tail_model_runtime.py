from __future__ import annotations

import numpy as np


class TailModelRuntimeV2:
    """
    HRRRCast forecast tail runtime.

    Reconstructs:

        shortcut_output =
            output_refine
          + diff_inputs_scaled
          + noised_input_slice

        unpadded_output

    Default crop reproduces the operational
    HRRRCast UnpadLayer behavior.
    """

    def __init__(
        self,
        crop_top=3,
        crop_bottom=2,
        crop_left=1,
        crop_right=0,
    ):

        self.crop_top = crop_top
        self.crop_bottom = crop_bottom
        self.crop_left = crop_left
        self.crop_right = crop_right

    # =====================================================
    # VALIDATION
    # =====================================================

    def validate(
        self,
        output_refine,
        diff_inputs_scaled,
        noised_input_slice,
    ):

        if output_refine.shape != diff_inputs_scaled.shape:

            raise ValueError(
                f"output_refine shape {output_refine.shape} "
                f"!= diff_inputs_scaled shape "
                f"{diff_inputs_scaled.shape}"
            )

        if output_refine.shape != noised_input_slice.shape:

            raise ValueError(
                f"output_refine shape {output_refine.shape} "
                f"!= noised_input_slice shape "
                f"{noised_input_slice.shape}"
            )

    # =====================================================
    # SHORTCUT OUTPUT
    # =====================================================

    def shortcut(
        self,
        output_refine,
        diff_inputs_scaled,
        noised_input_slice,
    ):

        self.validate(
            output_refine,
            diff_inputs_scaled,
            noised_input_slice,
        )

        shortcut = (
            output_refine
            + diff_inputs_scaled
            + noised_input_slice
        )

        return shortcut

    # =====================================================
    # UNPAD
    # =====================================================

    def unpad(
        self,
        shortcut,
    ):

        h = shortcut.shape[1]
        w = shortcut.shape[2]

        y0 = self.crop_top

        y1 = (
            h
            if self.crop_bottom == 0
            else h - self.crop_bottom
        )

        x0 = self.crop_left

        x1 = (
            w
            if self.crop_right == 0
            else w - self.crop_right
        )

        return shortcut[
            :,
            y0:y1,
            x0:x1,
            :
        ]

    # =====================================================
    # MAIN FORECAST
    # =====================================================

    def forecast(
        self,
        output_refine,
        diff_inputs_scaled,
        noised_input_slice,
    ):

        shortcut = self.shortcut(
            output_refine,
            diff_inputs_scaled,
            noised_input_slice,
        )

        forecast = self.unpad(
            shortcut
        )

        return forecast

    # =====================================================
    # EXTENDED OUTPUT
    # =====================================================

    def forecast_with_intermediates(
        self,
        output_refine,
        diff_inputs_scaled,
        noised_input_slice,
    ):

        shortcut = self.shortcut(
            output_refine,
            diff_inputs_scaled,
            noised_input_slice,
        )

        forecast = self.unpad(
            shortcut
        )

        return {
            "shortcut": shortcut,
            "forecast": forecast,
        }

    # =====================================================
    # DIAGNOSTICS
    # =====================================================

    @staticmethod
    def stats(
        name,
        arr,
    ):

        print()

        print(name)

        print(
            "shape:",
            arr.shape,
        )

        print(
            "mean:",
            float(arr.mean()),
        )

        print(
            "std:",
            float(arr.std()),
        )

        print(
            "min:",
            float(arr.min()),
        )

        print(
            "max:",
            float(arr.max()),
        )

    def summary(
        self,
        forecast,
    ):

        print()
        print("=" * 80)
        print("TAIL MODEL OUTPUT")
        print("=" * 80)

        self.stats(
            "forecast",
            forecast,
        )

        print()
        print("=" * 80)

    # =====================================================
    # VALIDATION AGAINST REFERENCE
    # =====================================================

    @staticmethod
    def rmse(
        reference,
        test,
    ):

        return np.sqrt(
            np.mean(
                (reference - test) ** 2
            )
        )

    def validate_forecast(
        self,
        reference,
        test,
    ):

        error = test - reference

        print()
        print("=" * 80)
        print("TAIL VALIDATION")
        print("=" * 80)

        print(
            "RMSE:",
            float(
                self.rmse(
                    reference,
                    test,
                )
            )
        )

        print(
            "MAX ABS:",
            float(
                np.max(
                    np.abs(error)
                )
            )
        )

        print(
            "MEAN ERROR:",
            float(
                error.mean()
            )
        )

        print(
            "STD ERROR:",
            float(
                error.std()
            )
        )

        print()
        print("=" * 80)


# =====================================================
# BACKWARD COMPATIBILITY
# =====================================================
#
# Existing code:
#
# from mantari.tail_model_runtime import (
#     TailModelRuntime
# )
#
# continues to work unchanged.
#

TailModelRuntime = TailModelRuntimeV2
