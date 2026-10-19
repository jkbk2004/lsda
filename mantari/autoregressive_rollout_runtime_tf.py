import os
import numpy as np
import tensorflow as tf

from fcst import make_noise


class AutoRegressiveRolloutRuntimeTF:

    def __init__(
        self,
        model,
        input_builder,
        diffusion_runtime,
        trace=False,
    ):
        self.model = model
        self.input_builder = input_builder
        self.diffusion = diffusion_runtime
        self.trace = trace

        #
        # Operational-style persistent anchors
        #
        self.member_anchors = {}

    def _stats(
        self,
        name,
        x,
    ):
        x = tf.convert_to_tensor(x)

        print(
            f"{name:30s}"
            f" mean={tf.reduce_mean(x).numpy(): .6f}"
            f" std={tf.math.reduce_std(x).numpy(): .6f}"
            f" min={tf.reduce_min(x).numpy(): .6f}"
            f" max={tf.reduce_max(x).numpy(): .6f}"
        )

    def _make_anchor_noise(
        self,
        state,
        member,
        ny,
        nx,
    ):

        n_channels = int(
            state.predicted_channels
        )

        return tf.random.stateless_normal(
            shape=(
                1,
                ny,
                nx,
                n_channels,
            ),
            seed=[0, member],
            dtype=tf.float32,
        )

    def forecast_hour(
        self,
        state,
        lead_hour,
        member=0,
    ):

        X = self.input_builder.build_input(
            state,
            lead_hour,
        )

        os.makedirs(
            "input_debug",
            exist_ok=True,
        )

        np.save(
            f"input_debug/tf_input_f{lead_hour:02d}.npy",
            X.numpy(),
        )

        ny = X.shape[1]
        nx = X.shape[2]

        #
        # Operational anchor behavior
        #
        if member not in self.member_anchors:

            self.member_anchors[member] = (
                self._make_anchor_noise(
                    state,
                    member,
                    ny,
                    nx,
                )
            )

            print(
                f"[ANCHOR INIT] member={member}"
            )

        anchor_noise = (
            self.member_anchors[member]
        )

        np.save(
            f"input_debug/tf_anchor_f{lead_hour:02d}.npy",
            anchor_noise.numpy(),
        )

        if self.trace:

            print()
            print("=" * 80)
            print(
                f"FORECAST HOUR F{lead_hour:02d}"
            )
            print("=" * 80)

            self._stats(
                "input",
                X,
            )

            self._stats(
                "anchor_noise",
                anchor_noise,
            )

        forecast = self.diffusion.predict(
            model=self.model,
            X=X,
            anchor_noise=anchor_noise,
            member=member,
            hour=lead_hour,
        )

        #
        # Operational _next_member_noise()
        #
        next_anchor = make_noise(
            anchor_noise,
            lead_hour,
            member,
            self.diffusion.noise_rho,
        )

        self.member_anchors[member] = (
            next_anchor
        )

        if self.trace:

            self._stats(
                "next_anchor",
                next_anchor,
            )

            self._stats(
                "forecast",
                forecast,
            )

        return forecast

    def rollout(
        self,
        state,
        lead_hours,
        member=0,
    ):

        forecasts = []

        if self.trace:

            print()
            print("#" * 80)
            print("STARTING ROLLOUT")
            print("#" * 80)

        for hour in range(
            1,
            lead_hours + 1,
        ):

            if self.trace:

                print()
                print("#" * 80)
                print(
                    f"ROLLOUT STEP F{hour:02d}"
                )
                print("#" * 80)

                self._stats(
                    "state before",
                    state.state_from_hour,
                )

            forecast = self.forecast_hour(
                state,
                hour,
                member,
            )

            forecasts.append(
                forecast
            )

            #
            # Operational rollout behavior
            #
            if hour % 6 == 0:

                print(
                    f"[ROLLOUT] update state F{hour:02d}"
                )

                state.state_from_hour = (
                    forecast
                )

            if self.trace:

                self._stats(
                    "state after",
                    state.state_from_hour,
                )

        return forecasts[-1]
