import numpy as np
from pathlib import Path
from datetime import datetime


class AnalysisNPZ:

    """
    Mantari analysis NPZ.

    Current version:
        - copies background NPZ
        - stores latent analysis
        - stores control vector

    Future version:
        latent_analysis
              ↓
        decoder/state reconstruction
              ↓
        replace forecast variables
              ↓
        operational forecast
    """

    VERSION = "2.0"

    def __init__(
        self,
        background_npz,
    ):

        self.background_npz = (
            Path(background_npz)
        )

        self.background = np.load(
            self.background_npz,
            allow_pickle=True,
        )

    # =================================================
    # VALIDATION
    # =================================================

    def validate_background(self):

        required = [

            "model_input",

            "pl_vars",

            "sfc_vars",

            "levels",

            "lats",

            "lons",
        ]

        missing = []

        for key in required:

            if key not in self.background:

                missing.append(
                    key
                )

        if missing:

            raise ValueError(

                "Missing NPZ keys: "
                + ", ".join(missing)
            )

        return True

    # =================================================
    # CREATE
    # =================================================

    def create(

        self,

        output_npz,

        latent_analysis,

        coefficients=None,

        metadata=None,
    ):

        self.validate_background()

        out = {}

        #
        # Copy original NPZ
        #

        for key in self.background.files:

            out[key] = (
                self.background[key]
            )

        #
        # Mantari analysis state
        #

        out[
            "latent_analysis"
        ] = latent_analysis

        #
        # PCA coefficients
        #

        if coefficients is not None:

            out[
                "analysis_coefficients"
            ] = coefficients

        #
        # Metadata
        #

        meta = {

            "mantari_version":
                self.VERSION,

            "created":
                datetime.utcnow().isoformat(),

            "source_npz":
                str(
                    self.background_npz
                ),
        }

        if metadata is not None:

            meta.update(
                metadata
            )

        out[
            "mantari_metadata"
        ] = str(meta)

        #
        # Save
        #

        output_npz = Path(
            output_npz
        )

        np.savez(
            output_npz,
            **out,
        )

        return output_npz

    # =================================================
    # SUMMARY
    # =================================================

    def summary(self):

        print()
        print("=" * 80)
        print("ANALYSIS NPZ")
        print("=" * 80)

        print(
            "source:",
            self.background_npz,
        )

        print()

        for key in self.background.files:

            arr = self.background[key]

            if hasattr(
                arr,
                "shape",
            ):

                print(
                    key,
                    arr.shape,
                )

            else:

                print(
                    key
                )


# =====================================================
# HELPERS
# =====================================================

def create_analysis_npz(

    background_npz,

    output_npz,

    latent_analysis,

    coefficients=None,

    metadata=None,
):

    writer = AnalysisNPZ(
        background_npz
    )

    return writer.create(

        output_npz=
            output_npz,

        latent_analysis=
            latent_analysis,

        coefficients=
            coefficients,

        metadata=
            metadata,
    )
