# mantari/latent_injection_runtime.py

from __future__ import annotations

import numpy as np


class LatentInjectionRuntime:
    """
    Stores the complete LSDA analysis state and
    applies perturbations to the latent tensor.

    State components:

        processed_inputs
        encoder_0_maxpooling
        encoder_1_maxpooling
        encoder_2_maxpooling  <-- control variable
        time_vec
        diff_inputs_scaled
        noised_input_slice
    """

    def __init__(
        self,
        processed,
        skip0,
        skip1,
        latent,
        time_vec,
        diff_inputs_scaled,
        noised_input_slice,
    ):

        self.processed = np.array(
            processed,
            copy=True,
        )

        self.skip0 = np.array(
            skip0,
            copy=True,
        )

        self.skip1 = np.array(
            skip1,
            copy=True,
        )

        self.latent = np.array(
            latent,
            copy=True,
        )

        self.time_vec = np.array(
            time_vec,
            copy=True,
        )

        self.diff_inputs_scaled = np.array(
            diff_inputs_scaled,
            copy=True,
        )

        self.noised_input_slice = np.array(
            noised_input_slice,
            copy=True,
        )

    # --------------------------------------------------
    # accessors
    # --------------------------------------------------

    def analysis_state(self):

        return {
            "processed": self.processed,
            "skip0": self.skip0,
            "skip1": self.skip1,
            "latent": self.latent,
            "time_vec": self.time_vec,
            "diff_inputs_scaled":
                self.diff_inputs_scaled,
            "noised_input_slice":
                self.noised_input_slice,
        }

    def latent_copy(self):

        return self.latent.copy()

    # --------------------------------------------------
    # perturbations
    # --------------------------------------------------

    def inject_channel(
        self,
        channel,
        epsilon,
    ):

        z = self.latent.copy()

        z[..., channel] += epsilon

        return z

    def inject_local_patch(
        self,
        channel,
        epsilon,
        radius=2,
    ):

        z = self.latent.copy()

        h = z.shape[1]
        w = z.shape[2]

        cy = h // 2
        cx = w // 2

        y0 = max(
            0,
            cy - radius,
        )

        y1 = min(
            h,
            cy + radius,
        )

        x0 = max(
            0,
            cx - radius,
        )

        x1 = min(
            w,
            cx + radius,
        )

        z[
            0,
            y0:y1,
            x0:x1,
            channel,
        ] += epsilon

        return z

    def inject_location(
        self,
        y,
        x,
        channel,
        epsilon,
    ):

        z = self.latent.copy()

        z[
            0,
            y,
            x,
            channel,
        ] += epsilon

        return z

    # --------------------------------------------------
    # diagnostics
    # --------------------------------------------------

    @staticmethod
    def rms(field):

        return np.sqrt(
            np.mean(field ** 2)
        )

    @staticmethod
    def stats(name, arr):

        print()

        print(name)

        print(
            "shape:",
            arr.shape,
        )

        print(
            "mean:",
            float(arr.mean()),
        )

        print(
            "std:",
            float(arr.std()),
        )

        print(
            "min:",
            float(arr.min()),
        )

        print(
            "max:",
            float(arr.max()),
        )

    def summary(self):

        print()
        print("=" * 80)
        print("LATENT INJECTION STATE")
        print("=" * 80)

        self.stats(
            "processed_inputs",
            self.processed,
        )

        self.stats(
            "encoder_0_maxpooling",
            self.skip0,
        )

        self.stats(
            "encoder_1_maxpooling",
            self.skip1,
        )

        self.stats(
            "latent",
            self.latent,
        )

        self.stats(
            "time_vec",
            self.time_vec,
        )

        print()
        print("=" * 80)

    # --------------------------------------------------
    # persistence
    # --------------------------------------------------

    def save(
        self,
        filename,
    ):

        np.savez_compressed(
            filename,

            processed=self.processed,

            skip0=self.skip0,

            skip1=self.skip1,

            latent=self.latent,

            time_vec=self.time_vec,

            diff_inputs_scaled=
                self.diff_inputs_scaled,

            noised_input_slice=
                self.noised_input_slice,
        )

    @classmethod
    def load(
        cls,
        filename,
    ):

        data = np.load(
            filename,
            allow_pickle=True,
        )

        return cls(
            processed=data["processed"],
            skip0=data["skip0"],
            skip1=data["skip1"],
            latent=data["latent"],
            time_vec=data["time_vec"],
            diff_inputs_scaled=
                data["diff_inputs_scaled"],
            noised_input_slice=
                data["noised_input_slice"],
        )
