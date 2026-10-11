# mantari/state.py

import numpy as np

from mantari.common import *


class State:
    """
    Runtime Mantari state.

    Stores:

        latent

    and eventually:

        coefficients
        forecast
        analysis

    without exposing workflow code
    to file paths.
    """

    def __init__(
        self,
        latent,
    ):

        self.latent = np.asarray(
            latent,
            dtype=np.float32,
        )

    # =================================================
    # FACTORIES
    # =================================================

    @classmethod
    def from_latent_file(
        cls,
        filename,
    ):

        latent = np.load(
            filename
        )

        return cls(
            latent=latent,
        )

    @classmethod
    def load_background(
        cls,
    ):
        """
        Load the validated latent
        background state.
        """

        latent = np.load(
            EXPERIMENTS_DIR
            / "latent"
            / "latent_background.npy"
        )

        return cls(
            latent=latent,
        )

    # =================================================
    # SAVE
    # =================================================

    def save(
        self,
        filename,
    ):

        np.save(
            filename,
            self.latent,
        )

    # =================================================
    # PROPERTIES
    # =================================================

    @property
    def shape(self):

        return self.latent.shape

    @property
    def ndim(self):

        return self.latent.ndim

    # =================================================
    # DIAGNOSTICS
    # =================================================

    def summary(self):

        print()
        print("=" * 80)
        print("STATE")
        print("=" * 80)

        print(
            "latent:",
            self.latent.shape,
        )

        print(
            "mean:",
            float(
                self.latent.mean()
            ),
        )

        print(
            "std:",
            float(
                self.latent.std()
            ),
        )

        print(
            "min:",
            float(
                self.latent.min()
            ),
        )

        print(
            "max:",
            float(
                self.latent.max()
            ),
        )

    # =================================================
    # STRING
    # =================================================

    def __repr__(self):

        return (

            f"State("
            f"shape={self.latent.shape}, "
            f"mean={self.latent.mean():.6f}"
            f")"
        )


# =====================================================
# LEGACY COMPATIBILITY
# =====================================================

def load_latent_background():

    return State.load_background()
