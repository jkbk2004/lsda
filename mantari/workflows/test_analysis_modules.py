#!/usr/bin/env python3

import numpy as np

from mantari.analysis import Analysis


def main():

    latent = np.zeros(
        (1, 34, 31, 256),
        dtype=np.float32,
    )

    coeff = np.zeros(
        (65,),
        dtype=np.float32,
    )

    analysis = Analysis(

        latent_background=latent,

        latent_analysis=latent,

        coefficients=coeff,
    )

    analysis.summary()

    print()
    print("PASS")


if __name__ == "__main__":
    main()
