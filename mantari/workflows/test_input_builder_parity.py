import numpy as np


def summarize(name, x):

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    print("shape =", x.shape)
    print("mean  =", np.mean(x))
    print("std   =", np.std(x))
    print("min   =", np.min(x))
    print("max   =", np.max(x))


def channel_errors(diff):

    errs = []

    for c in range(diff.shape[-1]):

        err = np.max(
            np.abs(diff[..., c])
        )

        errs.append((err, c))

    errs.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    return errs


def print_block(diff, start, end, name):

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    for c in range(start, end):

        err = np.max(
            np.abs(diff[..., c])
        )

        if err > 1.0e-10:

            print(
                f"channel={c:3d} "
                f"maxabs={err:.8e}"
            )


def main():

    tf_file = "tf_input_f02.npy"
    op_file = "op_input_f02.npy"

    tf_input = np.load(tf_file)
    op_input = np.load(op_file)

    summarize(
        "TF INPUT",
        tf_input,
    )

    summarize(
        "OP INPUT",
        op_input,
    )

    diff = tf_input - op_input

    print()
    print("=" * 80)
    print("GLOBAL ERROR")
    print("=" * 80)

    rmse = np.sqrt(
        np.mean(diff ** 2)
    )

    maxabs = np.max(
        np.abs(diff)
    )

    print("RMSE   =", rmse)
    print("MAXABS =", maxabs)

    print()
    print("=" * 80)
    print("TOP 30 CHANNEL ERRORS")
    print("=" * 80)

    errs = channel_errors(diff)

    for err, c in errs[:30]:

        print(
            f"channel={c:3d} "
            f"maxabs={err:.8e}"
        )

    print_block(
        diff,
        0,
        138,
        "PREDICTION BLOCK",
    )

    print_block(
        diff,
        138,
        180,
        "FORCING BLOCK",
    )

    print_block(
        diff,
        180,
        318,
        "NOISE BLOCK",
    )

    print_block(
        diff,
        318,
        329,
        "TAIL BLOCK",
    )

    y = 0
    x = 0

    print()
    print("=" * 80)
    print("CHANNELS 150-170 SAMPLE")
    print("=" * 80)

    print(
        "TF :",
        tf_input[0, y, x, 150:170]
    )

    print(
        "OP :",
        op_input[0, y, x, 150:170]
    )

    print(
        "DIF:",
        diff[0, y, x, 150:170]
    )

    print()
    print("=" * 80)
    print("TAIL SAMPLE")
    print("=" * 80)

    print(
        "TF :",
        tf_input[0, y, x, 318:329]
    )

    print(
        "OP :",
        op_input[0, y, x, 318:329]
    )

    print(
        "DIF:",
        diff[0, y, x, 318:329]
    )


if __name__ == "__main__":
    main()
