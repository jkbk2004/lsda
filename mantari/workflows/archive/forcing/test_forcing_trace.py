#!/usr/bin/env python3

import yaml
import numpy as np

from mantari.common import TEST_CONFIG

with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

gfs = np.load(
    cfg["gfs_npz"],
    allow_pickle=True,
)

forcing = gfs["model_input"]

print()

for idx in range(forcing.shape[0]):

    print("=" * 60)
    print("GFS INDEX", idx)
    print("=" * 60)

    print(
        "mean",
        np.mean(
            forcing[idx]
        )
    )

    print(
        "std",
        np.std(
            forcing[idx]
        )
    )

    print()

    for ch in range(
        forcing.shape[-1]
    ):

        if ch >= 20:
            break

        print(
            ch,
            np.mean(
                forcing[
                    idx,
                    ...,
                    ch
                ]
            )
        )
