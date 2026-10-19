import tensorflow as tf
import numpy as np

from mantari.autoregressive_rollout_runtime_tf import (
    AutoRegressiveRolloutRuntimeTF,
)


def stats(name, x):

    x = tf.convert_to_tensor(x)

    print(
        f"{name:30s}"
        f" mean={tf.reduce_mean(x).numpy(): .6f}"
        f" std={tf.math.reduce_std(x).numpy(): .6f}"
        f" min={tf.reduce_min(x).numpy(): .6f}"
        f" max={tf.reduce_max(x).numpy(): .6f}"
    )


class DummyState:

    def __init__(self):

        self.predicted_channels = tf.random.normal(
            (1, 64, 64, 138)
        )


class DummyInputBuilder:

    def build_input(
        self,
        state,
        lead_hour,
    ):

        pred = state.predicted_channels

        forcing = tf.ones(
            (1, 64, 64, 42),
            dtype=tf.float32,
        ) * lead_hour

        noise = tf.zeros(
            (1, 64, 64, 138),
            dtype=tf.float32,
        )

        tail = tf.ones(
            (1, 64, 64, 11),
            dtype=tf.float32,
        )

        X = tf.concat(
            [
                pred,
                forcing,
                noise,
                tail,
            ],
            axis=-1,
        )

        print()
        print("=" * 80)
        print(f"INPUT F{lead_hour:02d}")
        print("=" * 80)

        stats("pred block", pred)
        stats("forcing block", forcing)
        stats("noise block", noise)
        stats("tail block", tail)
        stats("full input", X)

        return X


class DummyDiffusion:

    def predict(
        self,
        model,
        X,
        anchor_noise,
        member,
        hour,
    ):

        pred = X[..., :138]

        fcst = pred + 0.1

        print(
            f"forecast hour={hour}"
        )

        stats(
            "forecast output",
            fcst,
        )

        return fcst


def main():

    state = DummyState()

    runtime = AutoRegressiveRolloutRuntimeTF(
        model=None,
        input_builder=DummyInputBuilder(),
        diffusion_runtime=DummyDiffusion(),
        trace=True,
    )

    print()
    print("#" * 80)
    print("INITIAL STATE")
    print("#" * 80)

    stats(
        "initial predicted_channels",
        state.predicted_channels,
    )

    forecasts = runtime.rollout(
        state=state,
        lead_hours=3,
        member=0,
    )

    print()
    print("#" * 80)
    print("FINAL STATE")
    print("#" * 80)

    stats(
        "final predicted_channels",
        state.predicted_channels,
    )

    print()

    for i, fcst in enumerate(
        forecasts,
        start=1,
    ):
        stats(
            f"F{i:02d}",
            fcst,
        )


if __name__ == "__main__":
    main()
