import numpy as np


class LatentForecastMapper:
    """
    Latent-space forecast mapper.

    Current pipeline:

        coeff_field (1054,65)
               ↓
        PCA reconstruction
               ↓
        latent
        (1,34,31,256)

    Returned representation:

        latent[0]
        (34,31,256)

    Future:

        coeff_field
              ↓
        latent
              ↓
        decoder
              ↓
        forecast state
    """

    def __init__(

        self,

        pca,

        latent_background,

        latent_modes=65,
    ):

        self.pca = pca

        self.latent_background = (
            latent_background
        )

        self.latent_modes = (
            latent_modes
        )

        #
        # Background coefficient field
        #
        # shape:
        #     (1054,65)
        #

        self.background_coeff_field = (

            self.pca.project(
                self.latent_background
            )
        )

        #
        # Global coefficient vector
        #
        # shape:
        #     (65,)
        #

        self.background_coeff = np.mean(

            self.background_coeff_field,

            axis=0,
        )

    # =================================================
    # GLOBAL VECTOR
    # → COEFFICIENT FIELD
    # =================================================

    def coefficient_field(
        self,
        coefficients,
    ):

        coeff_field = (
            self.background_coeff_field.copy()
        )

        delta = (

            coefficients[
                : self.latent_modes
            ]

            -

            self.background_coeff[
                : self.latent_modes
            ]
        )

        coeff_field[
            :,
            : self.latent_modes
        ] += delta[
            None,
            :
        ]

        return coeff_field

    # =================================================
    # SPATIAL COEFFICIENT FIELD
    # → LATENT
    # =================================================

    def latent_from_spatial_coefficients(
        self,
        coeff_field,
    ):

        ny = (
            self.latent_background.shape[1]
        )

        nx = (
            self.latent_background.shape[2]
        )

        nch = (
            self.latent_background.shape[3]
        )

        latent = (

            self.pca.reconstruct(

                coeff_field,

                ny,

                nx,

                nch,
            )
        )

        return latent

    # =================================================
    # GLOBAL VECTOR
    # → LATENT
    # =================================================

    def latent(
        self,
        coefficients,
    ):

        coeff_field = (
            self.coefficient_field(
                coefficients
            )
        )

        return self.latent_from_spatial_coefficients(
            coeff_field
        )

    # =================================================
    # SPATIAL COEFFICIENT FIELD
    # → REPRESENTATION
    # =================================================

    def from_spatial_coefficients(
        self,
        coeff_field,
    ):

        latent = (
            self.latent_from_spatial_coefficients(
                coeff_field
            )
        )

        return latent[0]

    # =================================================
    # GLOBAL VECTOR
    # → REPRESENTATION
    # =================================================

    def forecast(
        self,
        coefficients,
    ):

        latent = self.latent(
            coefficients
        )

        return latent[0]

    # =================================================
    # CALLABLE
    # =================================================

    def __call__(
        self,
        coefficients,
    ):

        return self.forecast(
            coefficients
        )

    # =================================================
    # DIAGNOSTICS
    # =================================================

    def perturbation_response(
        self,
        mode,
        sigma=1.0,
    ):

        coeff = (
            self.background_coeff.copy()
        )

        coeff[
            mode
        ] += sigma

        background = (
            self(
                self.background_coeff
            )
        )

        perturbed = (
            self(
                coeff
            )
        )

        return (

            background,

            perturbed,

            perturbed - background,
        )

    # =================================================
    # INFO
    # =================================================

    def summary(self):

        print()
        print("=" * 80)
        print("LATENT FORECAST MAPPER")
        print("=" * 80)

        print(
            "latent background:",
            self.latent_background.shape,
        )

        print(
            "latent modes:",
            self.latent_modes,
        )

        print(
            "background coeff field:",
            self.background_coeff_field.shape,
        )

        print(
            "global coeff vector:",
            self.background_coeff.shape,
        )

        print(
            "coeff mean:",
            float(
                self.background_coeff.mean()
            )
        )

        print(
            "coeff std:",
            float(
                self.background_coeff.std()
            )
        )

        print(
            "coeff min:",
            float(
                self.background_coeff.min()
            )
        )

        print(
            "coeff max:",
            float(
                self.background_coeff.max()
            )
        )

    # =================================================
    # STRING
    # =================================================

    def __repr__(self):

        return (

            "LatentForecastMapper("

            f"latent_modes={self.latent_modes}, "

            f"coeff_field={self.background_coeff_field.shape}"

            ")"
        )
