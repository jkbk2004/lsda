#!/usr/bin/env python3

import numpy as np
import yaml

from mantari.common import TEST_CONFIG


def main():

    with open(TEST_CONFIG) as f:
        cfg = yaml.safe_load(f)

    gfs = np.load(
        cfg["gfs_npz"],
        allow_pickle=True,
    )

    print()
    print("=" * 80)
    print("GFS NPZ FILES")
    print("=" * 80)

    for k in gfs.files:
        print(k)

    print()

    for k in gfs.files:

        print()
        print("=" * 80)
        print(k)
        print("=" * 80)

        try:

            v = gfs[k]

            print("type :", type(v))
            print("shape:", getattr(v, "shape", None))

            if isinstance(v, np.ndarray):

                if v.dtype == object:

                    try:
                        print(v.tolist())
                    except Exception:
                        print(v)

                elif v.size < 100:
                    print(v)

        except Exception as e:

            print("ERROR:", e)


if __name__ == "__main__":
    main()
