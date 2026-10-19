#!/usr/bin/env python3

import numpy as np


def compare(hour):

    print()
    print("#" * 80)
    print(f"HOUR {hour}")
    print("#" * 80)

    tf_noise = np.load(
        f"mantari_noise_f{hour:02d}.npy"
    )

    op_noise = np.load(
        f"operational_noise_f{hour:02d}.npy"
    )

    diff = tf_noise - op_noise

    rmse = np.sqrt(
        np.mean(diff ** 2)
    )

    mae = np.mean(
        np.abs(diff)
    )

    maxabs = np.max(
        np.abs(diff)
    )

    print()
    print("GLOBAL")

    print("RMSE   =", rmse)
    print("MAE    =", mae)
    print("MAXABS =", maxabs)

    print()
    print("STATS")

    print(
        "mantari mean =",
        np.mean(tf_noise)
    )

    print(
        "oper mean    =",
        np.mean(op_noise)
    )

    print(
        "mantari std  =",
        np.std(tf_noise)
    )

    print(
        "oper std     =",
        np.std(op_noise)
    )

    errs = []

    for c in range(
        tf_noise.shape[-1]
    ):

        err = np.max(
            np.abs(
                diff[..., c]
            )
        )

        errs.append(
            (err, c)
        )

    errs.sort(
        reverse=True
    )

    print()
    print("TOP 20 CHANNELS")

    for err, c in errs[:20]:

        print(
            f"{c:3d} {err:.8f}"
        )

    print()
    print("NOISE SAMPLE")

    print(
        "mantari :",
        tf_noise[
            0,
            0,
            0,
            :20
        ]
    )

    print(
        "oper    :",
        op_noise[
            0,
            0,
            0,
            :20
        ]
    )

    print(
        "diff    :",
        diff[
            0,
            0,
            0,
            :20
        ]
    )


def main():

    compare(1)
    compare(2)
    compare(3)

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
