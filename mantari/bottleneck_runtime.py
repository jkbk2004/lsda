from __future__ import annotations

import numpy as np


class BottleneckRuntime:

    def __init__(self):

        pass

    @staticmethod
    def flatten(z):

        return z.reshape(-1)

    @staticmethod
    def unflatten(vec, shape):

        return vec.reshape(shape)

    @staticmethod
    def perturb_channel(
        z,
        channel,
        eps,
    ):

        z2 = z.copy()

        z2[..., channel] += eps

        return z2

    @staticmethod
    def perturb_local_patch(
        z,
        channel,
        eps,
        radius=2,
    ):

        zz = z.copy()

        h = zz.shape[1]
        w = zz.shape[2]

        cy = h // 2
        cx = w // 2

        zz[
            0,
            cy-radius:cy+radius,
            cx-radius:cx+radius,
            channel,
        ] += eps

        return zz

    @staticmethod
    def rms(delta):

        return np.sqrt(
            np.mean(delta ** 2)
        )
