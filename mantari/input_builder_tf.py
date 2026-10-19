from __future__ import annotations

import tensorflow as tf

from mantari.time_encoding_tf import (
    build_date_encoding,
)


class InputBuilderTF:

    def __init__(
        self,
        rollout_hour: int = 6,
    ):
        self.rollout_hour = rollout_hour

    def _stats(
        self,
        name,
        x,
    ):

        print(
            f"{name:25s}"
            f" mean={tf.reduce_mean(x).numpy(): .6f}"
            f" std={tf.math.reduce_std(x).numpy(): .6f}"
            f" min={tf.reduce_min(x).numpy(): .6f}"
            f" max={tf.reduce_max(x).numpy(): .6f}"
        )

    def build_input(
        self,
        state,
        lead_hour: int,
    ):

        ny = state.state_from_hour.shape[1]
        nx = state.state_from_hour.shape[2]

        forcing_idx = max(
            0,
            lead_hour - 1,
        )

        forcing_idx = min(
            forcing_idx,
            state.forcing_input.shape[0] - 1,
        )

        forcing = state.forcing_input[
            forcing_idx : forcing_idx + 1
        ]

        date_encoding = build_date_encoding(
            state.init_datetime,
            lead_hour,
            ny,
            nx,
        )

        #
        # OPERATIONAL PLACEHOLDER
        #
        step_channel = tf.ones(
            (
                1,
                ny,
                nx,
                1,
            ),
            dtype=tf.float32,
        )

        lead_encoding = tf.fill(
            (
                1,
                ny,
                nx,
                1,
            ),
            tf.constant(
                lead_hour / self.rollout_hour,
                dtype=tf.float32,
            ),
        )

        diffusion_placeholder = tf.ones(
            (
                1,
                ny,
                nx,
                state.predicted_channels,
            ),
            dtype=tf.float32,
        )

        X = tf.concat(
            [
                state.state_from_hour,      # 138
                forcing,                    # 42
                diffusion_placeholder,      # 138
                state.static_fields,        # 2
                date_encoding,              # 7
                step_channel,               # 1
                lead_encoding,              # 1
            ],
            axis=-1,
        )

        #
        # DEBUG
        #
        print()
        print("=" * 80)
        print(f"INPUT BUILDER F{lead_hour:02d}")
        print("=" * 80)

        print(
            "forcing_idx =",
            forcing_idx,
        )

        print()

        self._stats(
            "state_from_hour",
            state.state_from_hour,
        )

        self._stats(
            "forcing",
            forcing,
        )

        self._stats(
            "diffusion_placeholder",
            diffusion_placeholder,
        )

        self._stats(
            "date_encoding",
            date_encoding,
        )

        self._stats(
            "step_channel",
            step_channel,
        )

        self._stats(
            "lead_encoding",
            lead_encoding,
        )

        print()
        print("CHANNELS 150-170")

        print(
            X[0, 0, 0, 150:170].numpy()
        )

        print()
        print("SUSPICIOUS CHANNELS")

        for c in [
            158,
            159,
            160,
            161,
        ]:

            print(
                c,
                float(
                    X[0, 0, 0, c]
                ),
            )

        print()
        print("TAIL CHANNELS")

        print(
            X[0, 0, 0, 318:329].numpy()
        )

        print()

        print(
            "step value =",
            float(
                X[0, 0, 0, 327]
            ),
        )

        print(
            "lead value =",
            float(
                X[0, 0, 0, 328]
            ),
        )

        print()
        print("INPUT SHAPE")

        print(X.shape)

        return X
