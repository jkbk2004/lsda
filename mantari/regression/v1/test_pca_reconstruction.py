import numpy as np

from mantari.common import *


def run():

    latent = np.load(
        LATENT_BACKGROUND
    )

    recon = np.load(
        LATENT_RECON_065
    )

    rmse = np.sqrt(
        np.mean(
            (latent - recon) ** 2
        )
    )

    assert rmse < 0.11, (
        f"PCA RMSE too large: {rmse}"
    )

    print(
        "PASS PCA RMSE",
        rmse,
    )


if __name__ == "__main__":
    run()
