import os
import numpy as np
import tensorflow as tf

from mantari.input_builder_tf import InputBuilderTF
from mantari.autoregressive_rollout_runtime_tf import (
    AutoRegressiveRolloutRuntimeTF,
)

# import whatever you use to create the real state
# from mantari.xxx import create_state


def stats(name, x):

    x = tf.convert_to_tensor(x)

    print(
        f"{name:30s}"
        f" mean={tf.reduce_mean(x).numpy(): .6f}"
        f" std={tf.math.reduce_std(x).numpy(): .6f}"
        f" min={tf.reduce_min(x).numpy(): .6f}"
        f" max={tf.reduce_max(x).numpy(): .6f}"
    )


def dump_input(input_builder, state, lead_hour):

    X = input_builder.build_input(
        state,
        lead_hour,
    )

    filename = os.path.abspath(
        f"tf_input_f{lead_hour:02d}.npy"
    )

    np.save(
        filename,
        X.numpy(),
    )

    print()
    print("=" * 80)
    print(f"F{lead_hour:02d}")
    print("=" * 80)

    print("saved:", filename)
    print("exists:", os.path.exists(filename))
    print("shape :", X.shape)

    stats("full input", X)

    print()
    print("forcing block sample")

    print(
        X[0, 0, 0, 138:180].numpy()
    )

    print()
    print("tail block sample")

    print(
        X[0, 0, 0, 318:329].numpy()
    )

    return X


def main():

    #
    # REPLACE THIS WITH YOUR REAL STATE CREATION
    #
    state = create_state()

    input_builder = InputBuilderTF()

    print()
    print("#" * 80)
    print("F01")
    print("#" * 80)

    x1 = dump_input(
        input_builder,
        state,
        1,
    )

    #
    # simulate rollout update
    #
    if hasattr(state, "predicted_channels"):

        pred = state.predicted_channels

        print()
        stats(
            "state before update",
            pred,
        )

        state.predicted_channels = pred

        stats(
            "state after update",
            state.predicted_channels,
        )

    print()
    print("#" * 80)
    print("F02")
    print("#" * 80)

    x2 = dump_input(
        input_builder,
        state,
        2,
    )

    print()
    print("#" * 80)
    print("F03")
    print("#" * 80)

    x3 = dump_input(
        input_builder,
        state,
        3,
    )

    print()
    print("=" * 80)
    print("FILES")
    print("=" * 80)

    for f in [
        "tf_input_f01.npy",
        "tf_input_f02.npy",
        "tf_input_f03.npy",
    ]:

        print(
            f,
            os.path.exists(f),
        )


if __name__ == "__main__":
    main()
