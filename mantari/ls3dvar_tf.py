"""
mantari/ls3dvar_tf.py

Latent-space 3DVar (LS-3DVar) core for HRRRCast, TensorFlow / autodiff.

State map (anchored decode, HRRRCast in denoise mode at diffusion step t):

    c      = c_b + sigma_c * v                  control, preconditioned
    x(v)   = x_b + unpad( refine(c) - refine(c_b) )

    c is any subset of {latent, skip1, skip0} (decoder inputs from the
    encoder). Everything not in the control stays at its background value.

Cost (B = diag(sigma_c^2) in control space, R = diag(sigma_o^2)):

    J(v) = 1/2 v.v  +  1/2 sum_k ((H_k x(v) - y_k) / sigma_o_k)^2

H is a point sampler: obs k = (channel, i, j) on the unpadded grid, in the
normalized units of model_input. Gradient comes from tf.GradientTape through
DecoderRuntime, so no hand-written adjoint is needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import tensorflow as tf

CONTROL_NAMES = ("latent", "skip1", "skip0")


# =============================================================================
# Observations
# =============================================================================

@dataclass
class PointObs:
    channel: int
    i: int
    j: int
    value: float          # observed value, normalized units
    sigma: float          # obs error std, normalized units
    name: str = ""


@dataclass
class ObsSet:
    obs: list[PointObs] = field(default_factory=list)

    def __len__(self):
        return len(self.obs)

    def tensors(self):
        idx = np.array([[o.i, o.j, o.channel] for o in self.obs], np.int32)
        y = np.array([o.value for o in self.obs], np.float32)
        s = np.array([o.sigma for o in self.obs], np.float32)
        return tf.constant(idx), tf.constant(y), tf.constant(s)


def point_operator(x, idx):
    """H x for point obs. x: (1, H, W, C) -> (n_obs,)"""
    return tf.gather_nd(x[0], idx)


# =============================================================================
# Control space
# =============================================================================

class ControlSpace:
    """Packs/unpacks the preconditioned control vector v (float64 for scipy)."""

    def __init__(self, background: dict, names, b_scale=1.0):
        self.names = list(names)
        for n in self.names:
            if n not in CONTROL_NAMES:
                raise ValueError(f"unknown control {n!r}; choose from {CONTROL_NAMES}")
        self.cb = {n: tf.constant(background[n], tf.float32) for n in self.names}
        # per-channel std of the background field as B^(1/2) (diagonal)
        self.sigma = {}
        for n in self.names:
            a = np.asarray(background[n], np.float32)
            s = a.reshape(-1, a.shape[-1]).std(axis=0)
            s = np.where(s > 1e-6, s, 1e-6) * b_scale
            self.sigma[n] = tf.constant(s.reshape((1,) * (a.ndim - 1) + (-1,)), tf.float32)
        self.shapes = {n: tuple(background[n].shape) for n in self.names}
        self.sizes = {n: int(np.prod(self.shapes[n])) for n in self.names}
        self.size = sum(self.sizes.values())

    def unpack(self, v_flat):
        out, k = {}, 0
        for n in self.names:
            m = self.sizes[n]
            out[n] = tf.reshape(v_flat[k:k + m], self.shapes[n])
            k += m
        return out

    def controls(self, v_flat):
        """c = c_b + sigma * v"""
        v = self.unpack(v_flat)
        return {n: self.cb[n] + self.sigma[n] * v[n] for n in self.names}


# =============================================================================
# State map + cost
# =============================================================================

class LS3DVar:
    """
    decoder  : DecoderRuntime instance (decode_features(proc_out, skip1, skip0,
               processed, time_vec) -> {"refine": ...}); must be differentiable.
    taps     : dict with latent, skip1, skip0, processed, time_vec, refine_b
               (background, from the encoder / reference taps)
    x_b      : (1, H, W, C) background state, unpadded, normalized
    unpad    : callable padded -> unpadded (TailModelRuntimeTF.unpad)
    """

    def __init__(self, decoder, taps, x_b, unpad, control_names=("latent",),
                 b_scale=1.0):
        self.decoder = decoder
        self.unpad = unpad
        self.fixed = {k: tf.constant(taps[k], tf.float32)
                      for k in ("latent", "skip1", "skip0", "processed", "time_vec")}
        self.refine_b = tf.constant(taps["refine_b"], tf.float32)
        self.x_b = tf.constant(x_b, tf.float32)
        self.space = ControlSpace(taps, control_names, b_scale)
        self.history = []

    # --- forward map -------------------------------------------------------
    def decode(self, c):
        a = {**self.fixed, **c}
        out = self.decoder.decode_features(
            a["latent"], a["skip1"], a["skip0"], a["processed"], a["time_vec"])
        return out["refine"]

    def state(self, v_flat):
        c = self.space.controls(v_flat)
        return self.x_b + self.unpad(self.decode(c) - self.refine_b)

    # --- cost --------------------------------------------------------------
    def cost_terms(self, v_flat, obs_t):
        idx, y, s = obs_t
        x = self.state(v_flat)
        d = (point_operator(x, idx) - y) / s
        jb = 0.5 * tf.reduce_sum(tf.square(v_flat))
        jo = 0.5 * tf.reduce_sum(tf.square(d))
        return jb, jo, x

    def value_and_grad(self, v_flat, obs_t):
        v = tf.convert_to_tensor(v_flat, tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(v)
            jb, jo, _ = self.cost_terms(v, obs_t)
            j = jb + jo
        g = tape.gradient(j, v)
        if g is None:
            raise RuntimeError(
                "No gradient through the decoder. DecoderRuntime probably converts "
                "to numpy internally; use DecoderRuntimeTF / keras layers instead.")
        return float(j), float(jb), float(jo), g

    # --- checks ------------------------------------------------------------
    def gradient_test(self, obs_t, v0=None, seed=0, alphas=None):
        """Taylor test: (J(v+a h) - J(v)) / (a g.h) -> 1 as a -> 0."""
        n = self.space.size
        rng = np.random.default_rng(seed)
        v0 = np.zeros(n, np.float32) if v0 is None else v0.astype(np.float32)
        h = rng.standard_normal(n).astype(np.float32)
        h /= np.linalg.norm(h)
        j0, _, _, g = self.value_and_grad(v0, obs_t)
        gh = float(tf.reduce_sum(g * h))
        rows = []
        for a in alphas or [1e0, 1e-1, 1e-2, 1e-3]:
            ja, _, _, _ = self.value_and_grad(v0 + a * h, obs_t)
            rows.append((a, (ja - j0) / (a * gh + 1e-30)))
        return gh, rows

    # --- minimization -----------------------------------------------------
    def minimize(self, obs_t, maxiter=50, gtol=1e-6, v0=None, verbose=True):
        from scipy.optimize import minimize

        n = self.space.size
        v0 = np.zeros(n) if v0 is None else np.asarray(v0, np.float64)
        self.history = []

        def fun(v):
            j, jb, jo, g = self.value_and_grad(v.astype(np.float32), obs_t)
            gn = float(tf.norm(g))
            self.history.append((j, jb, jo, gn))
            if verbose:
                print(f"  it {len(self.history):3d}  J={j:.6e}  Jb={jb:.4e}  "
                      f"Jo={jo:.4e}  |g|={gn:.3e}")
            return j, g.numpy().astype(np.float64)

        res = minimize(fun, v0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, gtol=gtol))
        v = res.x.astype(np.float32)
        return v, res
