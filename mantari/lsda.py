from mantari.analysis import (
    Analysis,
)

from mantari.spatial_control_vector import (
    SpatialPCAControlVector,
)


class LSDA:
    """
    Latent-space 3DVAR.

    State:

        coeff_field

        shape:
            (1054,65)

    Control vector:

        flatten(coeff_field)

        shape:
            (68510,)
    """

    def __init__(

        self,

        pca,

        latent_background,

        optimizer,
    ):

        self.pca = pca

        self.latent_background = (
            latent_background
        )

        self.optimizer = (
            optimizer
        )

        #
        # Background coefficient field
        #
        # Shape:
        #
        # (1054,65)
        #

        self.background_coeff_field = (

            self.pca.project(
                self.latent_background
            )
        )

    # =================================================
    # CONTROL VECTOR
    # =================================================

    def create_control_vector(self):

        return (
            SpatialPCAControlVector
            .from_background_coeff_field(
                self.background_coeff_field
            )
        )

    # =================================================
    # LATENT RECONSTRUCTION
    # =================================================

    def reconstruct_latent(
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
    # SOLVER
    # =================================================

    def solve(
        self,
        cost_function,
    ):

        control = (
            self.create_control_vector()
        )

        #
        # Optimizer vector
        #
        # (68510,)
        #

        x0 = (
            control.flatten_background()
        )

        x_opt, cost_history, grad_history = (

            self.optimizer.optimize(

                cost_function,

                x0,
            )
        )

        #
        # Restore
        #
        # (1054,65)
        #

        control.update_from_vector(
            x_opt
        )

        latent_analysis = (

            self.reconstruct_latent(
                control.analysis
            )
        )

        analysis = Analysis(

            latent_background=
                self.latent_background,

            latent_analysis=
                latent_analysis,

            coefficients=
                control.analysis,

            cost_history=
                cost_history,

            grad_history=
                grad_history,
        )

        return analysis

    # =================================================
    # INFORMATION
    # =================================================

    @property
    def control_shape(self):

        return (
            self.background_coeff_field.shape
        )

    @property
    def control_size(self):

        return int(
            self.background_coeff_field.size
        )

    # =================================================
    # SUMMARY
    # =================================================

    def summary(self):

        print()
        print("=" * 80)
        print("LSDA")
        print("=" * 80)

        print(
            "latent background:",
            self.latent_background.shape,
        )

        print(
            "background coeff field:",
            self.background_coeff_field.shape,
        )

        print(
            "control size:",
            self.control_size,
        )

        print(
            "optimizer:",
            self.optimizer,
        )

    # =================================================
    # STRING
    # =================================================

    def __repr__(self):

        return (

            "LSDA("

            f"control_shape="
            f"{self.control_shape}, "

            f"control_size="
            f"{self.control_size}"

            ")"
        )
