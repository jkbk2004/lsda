import os
import numpy as np
import tensorflow as tf

from mantari.autoregressive_rollout_runtime_tf import (
    AutoRegressiveRolloutRuntimeTF,
)

from mantari.input_builder_tf import InputBuilderTF
from mantari.diffusion_runtime_tf import DiffusionRuntimeTF


def stats(name, x):

    x = tf.convert_to_tensor(x)

    print(
        f"{name:30s}"
        f" mean={tf.reduce_mean(x).numpy(): .6f}"
        f" std={tf.math.reduce_std(x).numpy(): .6f}"
        f" min={tf.reduce_min(x).numpy(): .6f}"
        f" max={tf.reduce_max(x).numpy(): .6f}"
    )


class DumpingRuntime(AutoRegressiveRolloutRuntimeTF):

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

        xfile = (
            f"input_debug/"
            f"tf_input_f{lead_hour:02d}.npy"
        )

        np.save(
            xfile,
            X.numpy(),
        )

        print()
        print("=" * 80)
        print(f"F{lead_hour:02d}")
        print("=" * 80)

        print("saved:", xfile)
        print("shape:", X.shape)

        stats("input", X)

        print()
        print("forcing[150:170]")

        print(
            X[0, 0, 0, 150:170].numpy()
        )

        print()
        print("tail[318:329]")

        print(
            X[0, 0, 0, 318:329].numpy()
        )

        ny = X.shape[1]
        nx = X.shape[2]

        anchor_noise = self._make_anchor_noise(
            state,
            member,
            ny,
            nx,
        )

        nfile = (
            f"input_debug/"
            f"tf_anchor_f{lead_hour:02d}.npy"
        )

        np.save(
            nfile,
            anchor_noise.numpy(),
        )

        print(
            "saved:",
            nfile,
        )

        return self.diffusion.predict(
            model=self.model,
            X=X,
            anchor_noise=anchor_noise,
            member=member,
            hour=lead_hour,
        )


def main():

    #
    # IMPORT THE EXACT OBJECTS USED IN
    # test_rollout_runtime_reproduction.py
    #
    from mantari.workflows.test_rollout_runtime_reproduction import (
        model,
        state,
    )

    runtime = DumpingRuntime(
        model=model,
        input_builder=InputBuilderTF(),
        diffusion_runtime=DiffusionRuntimeTF(),
        trace=True,
    )

    runtime.rollout(
        state=state,
        lead_hours=3,
        member=0,
    )

    print()
    print("=" * 80)
    print("FILES WRITTEN")
    print("=" * 80)

    for f in sorted(
        os.listdir("input_debug")
    ):
        print(f)


if __name__ == "__main__":
    main()
