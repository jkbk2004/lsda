import numpy as np


class LatentPCA:

    def __init__(
        self,
        mean_state,
        basis,
        nmodes=65,
    ):
        """
        Parameters
        ----------
        mean_state : ndarray
            Shape (1, 256)

        basis : ndarray
            Shape (256, 256)
            PCA basis returned by SVD.

        nmodes : int
            Number of PCA modes to retain.
        """

        self.mean_state = mean_state
        self.basis = basis
        self.nmodes = nmodes

    # =================================================
    # SHAPE HELPERS
    # =================================================

    def flatten_latent(
        self,
        latent,
    ):
        """
        (1,34,31,256)
            ->
        (1054,256)
        """

        latent = latent[0]

        ny, nx, nch = latent.shape

        X = latent.reshape(
            -1,
            nch,
        )

        return X, ny, nx, nch

    # =================================================
    # PROJECT
    # =================================================

    def project(
        self,
        latent,
    ):
        """
        latent
            ->
        PCA coefficient field

        Returns
        -------
        coeff

        shape:
            (1054,nmodes)
        """

        X, _, _, _ = self.flatten_latent(
            latent
        )

        Xc = (
            X
            - self.mean_state
        )

        coeff = (
            Xc
            @ self.basis.T
        )

        coeff = coeff[
            :,
            : self.nmodes
        ]

        return coeff

    # =================================================
    # RECONSTRUCT
    # =================================================

    def reconstruct(
        self,
        coeff,
        ny,
        nx,
        nch,
    ):
        """
        coeff

        shape:
            (1054,nmodes)

        ->
        latent

        shape:
            (1,34,31,256)
        """

        Xrec = (
            coeff
            @ self.basis[
                : self.nmodes,
                :
            ]
        )

        Xrec += self.mean_state

        latent = Xrec.reshape(
            ny,
            nx,
            nch,
        )

        return latent[
            np.newaxis,
            ...
        ]

    # =================================================
    # RMSE
    # =================================================

    def reconstruction_rmse(
        self,
        latent,
    ):
        """
        Convenience function.
        """

        X, ny, nx, nch = (
            self.flatten_latent(
                latent
            )
        )

        coeff = self.project(
            latent
        )

        latent_rec = (
            self.reconstruct(
                coeff,
                ny,
                nx,
                nch,
            )
        )

        rmse = np.sqrt(
            np.mean(
                (
                    latent_rec
                    - latent
                ) ** 2
            )
        )

        return rmse
