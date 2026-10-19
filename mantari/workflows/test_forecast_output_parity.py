#!/usr/bin/env python3

import numpy as np


def summarize(name, x):

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    print("shape =", x.shape)

    print(
        "mean =",
        float(np.mean(x))
    )

    print(
        "std  =",
        float(np.std(x))
    )

    print(
        "min  =",
        float(np.min(x))
    )

    print(
        "max  =",
        float(np.max(x))
    )


def compare(tf_fcst, op_fcst):

    diff = tf_fcst - op_fcst

    print()
    print("=" * 80)
    print("GLOBAL")
    print("=" * 80)

    print(
        "RMSE =",
        np.sqrt(
            np.mean(diff ** 2)
        )
    )

    print(
        "MAE =",
        np.mean(
            np.abs(diff)
        )
    )

    print(
        "MAXABS =",
        np.max(
            np.abs(diff)
        )
    )

    print()
    print("=" * 80)
    print("TOP CHANNEL ERRORS")
    print("=" * 80)

    errs = []

    for c in range(
        tf_fcst.shape[-1]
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

    for err, c in errs[:30]:

        print(
            f"channel={c:3d} "
            f"maxabs={err:.8f}"
        )

    print()
    print("=" * 80)
    print("CHANNEL MEANS")
    print("=" * 80)

    for c in range(
        tf_fcst.shape[-1]
    ):

        tf_mean = np.mean(
            tf_fcst[..., c]
        )

        op_mean = np.mean(
            op_fcst[..., c]
        )

        if abs(tf_mean - op_mean) > 1e-5:

            print(
                f"{c:3d}",
                tf_mean,
                op_mean,
            )


def main():

    for hour in [1, 2, 3]:

        print()
        print("#" * 80)
        print(
            f"FORECAST HOUR {hour}"
        )
        print("#" * 80)

        tf_fcst = np.load(
            f"mantari_forecast_f{hour:02d}.npy"
        )

        op_fcst = np.load(
            f"operational_forecast_f{hour:02d}.npy"
        )

        summarize(
            "MANTARI",
            tf_fcst,
        )

        summarize(
            "OPERATIONAL",
            op_fcst,
        )

        compare(
            tf_fcst,
            op_fcst,
        )


if __name__ == "__main__":
    main()
