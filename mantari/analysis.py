import numpy as np

from mantari.common import *


class Analysis:

    def __init__(
        self,
        latent_background,
        latent_analysis,
        coefficients,
        cost_history=None,
        grad_history=None,
    ):

        self.latent_background = (
            latent_background
        )

        self.latent_analysis = (
            latent_analysis
        )

        self.coefficients = (
            coefficients
        )

        self.cost_history = (
            cost_history
        )

        self.grad_history = (
            grad_history
        )

    def summary(self):

        print()
        print("=" * 80)
        print("ANALYSIS")
        print("=" * 80)

        print(
            "background:",
            self.latent_background.shape,
        )

        print(
            "analysis:",
            self.latent_analysis.shape,
        )

        print(
            "coefficients:",
            self.coefficients.shape,
        )

        if self.cost_history is not None:

            print(
                "initial cost:",
                float(
                    self.cost_history[0]
                )
            )

            print(
                "final cost:",
                float(
                    self.cost_history[-1]
                )
            )

    def save(self):

        np.save(
            LSDA_DIR
            / "latent_analysis.npy",
            self.latent_analysis,
        )

        np.save(
            LSDA_DIR
            / "analysis_coefficients.npy",
            self.coefficients,
        )

        if self.cost_history is not None:

            np.save(
                LSDA_DIR
                / "cost_history.npy",
                self.cost_history,
            )

        if self.grad_history is not None:

            np.save(
                LSDA_DIR
                / "grad_history.npy",
                self.grad_history,
            )
