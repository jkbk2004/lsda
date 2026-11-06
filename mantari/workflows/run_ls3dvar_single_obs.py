#!/usr/bin/env python3
"""
mantari/workflows/run_ls3dvar_single_obs.py

Single-observation LS-3DVar experiment (first test of the analysis system).

    background  : hrrr npz (+ gfs) -> HRRRCast denoise-mode input at step t
    control     : latent  [+ skip1] [+ skip0]   (preconditioned, diag B)
    state map   : x(v) = x_b + unpad(refine(c_b + sigma v) - refine(c_b))
    obs         : point obs on the unpadded grid, normalized units
    minimizer   : L-BFGS-B (scipy), gradient from tf.GradientTape

Reports: gradient (Taylor) test, J history, O-B / O-A at the obs, the
increment at the obs vs the reference value of a diagonal state-space B,
the increment's horizontal extent, and the channels it spreads into.
Writes the analysis npz (model_input state channels replaced) and the
increment.

Obs spec: CHANNEL:I:J:INNOV:SIGMA_O    (innovation y - H x_b, normalized)
    e.g. --obs TMP_850:133:123:1.0:0.5   (default: grid centre, +1 sigma)

Run:
    python -m mantari.workflows.run_ls3dvar_single_obs
    python -m mantari.workflows.run_ls3dvar_single_obs --control latent skip1
    python -m mantari.workflows.run_ls3dvar_single_obs --t 100 --noisy --b-scale 2
"""
import argparse
import sys

import numpy as np
import tensorflow as tf

from mantari.workflows.test_decode_parity import (
    CUSTOM_OBJECTS, SKIP0_LAYER, SKIP1_LAYER, PROCESSED_LAYER, TIME_VEC_LAYER,
    MODEL_PATH, banner, load_config, to_np,
)
from mantari.workflows.test_encode_decode_roundtrip import (
    REFINE_LAYER, build_roundtrip_input, channel_names,
)
from mantari.encoder_runtime import EncoderRuntime
from mantari.decoder_runtime import DecoderRuntime
from mantari.tail_model_runtime_tf import TailModelRuntimeTF
from mantari.ls3dvar_tf import LS3DVar, ObsSet, PointObs


def parse_obs(specs, names, x_b):
    H, W = x_b.shape[1:3]
    out = []
    for s in specs or [f"TMP_850:{H // 2}:{W // 2}:1.0:0.5"]:
        ch, i, j, innov, sig = s.split(":")
        c = names.index(ch) if (names and ch in names) else int(ch)
        i, j = int(i), int(j)
        if not (0 <= i < H and 0 <= j < W):
            raise ValueError(f"obs {s}: (i,j) outside grid {H}x{W}")
        value = float(x_b[0, i, j, c]) + float(innov)
        out.append(PointObs(c, i, j, value, float(sig), names[c] if names else ch))
    return ObsSet(out)


def efold_radius(inc2d, i, j):
    """Distance (grid pts) where |increment| drops below 1/e of its value at (i,j)."""
    a0 = abs(inc2d[i, j])
    if a0 == 0:
        return 0.0
    yy, xx = np.indices(inc2d.shape)
    r = np.hypot(yy - i, xx - j)
    rb = np.arange(0, int(r.max()) + 1)
    prof = np.array([np.abs(inc2d[(r >= k) & (r < k + 1)]).mean() for k in rb])
    below = np.where(prof < a0 / np.e)[0]
    return float(below[0]) if below.size else float(rb[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hrrr-npz", default=None)
    ap.add_argument("--gfs-npz", default=None)
    ap.add_argument("--obs", nargs="*", default=None, help="CHANNEL:I:J:INNOV:SIGMA_O")
    ap.add_argument("--control", nargs="+", default=["latent"],
                    choices=["latent", "skip1", "skip0"])
    ap.add_argument("--b-scale", type=float, default=1.0,
                    help="B^(1/2) = b_scale * per-channel std of background control")
    ap.add_argument("--t", type=int, default=0)
    ap.add_argument("--noisy", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lead-hours", type=int, default=1)
    ap.add_argument("--maxiter", type=int, default=30)
    ap.add_argument("--skip-gradtest", action="store_true")
    ap.add_argument("--out", default="/tmp/ls3dvar_analysis.npz")
    ap.add_argument("--out-inc", default="/tmp/ls3dvar_increment.npz")
    args = ap.parse_args()

    banner("LOAD MODEL + BACKGROUND")
    model = tf.keras.models.load_model(str(MODEL_PATH), custom_objects=CUSTOM_OBJECTS,
                                       compile=False, safe_mode=False)
    cfg = load_config()
    hrrr_path = args.hrrr_npz or cfg["hrrr_npz"]
    gfs_path = args.gfs_npz or cfg["gfs_npz"]
    X, n_state, info = build_roundtrip_input(
        hrrr_path, gfs_path, args.t, args.seed, not args.noisy, args.lead_hours)
    x_b = X[..., :n_state].copy()
    hrrr = np.load(hrrr_path, allow_pickle=True)
    names = channel_names(hrrr)
    print(f"init={info['init']}  t={info['t']}  clean={info['clean']}  "
          f"x_b={x_b.shape}  control={args.control}  b_scale={args.b_scale}")

    L = model.get_layer
    tap_model = tf.keras.Model(model.input, [
        L(SKIP0_LAYER).output, L(SKIP1_LAYER).output, L(PROCESSED_LAYER).output,
        L(TIME_VEC_LAYER).output,
    ])
    skip0, skip1, processed, time_vec = [to_np(t) for t in tap_model(X, training=False)]
    latent = to_np(EncoderRuntime(model).encode(X))
    decoder = DecoderRuntime(model)
    refine_b = to_np(decoder.decode_features(
        tf.constant(latent), tf.constant(skip1), tf.constant(skip0),
        tf.constant(processed), tf.constant(time_vec))["refine"])
    taps = dict(latent=latent, skip1=skip1, skip0=skip0, processed=processed,
                time_vec=time_vec, refine_b=refine_b)

    tail = TailModelRuntimeTF()
    var = LS3DVar(decoder, taps, x_b, tail.unpad, args.control, args.b_scale)
    print(f"control size: {var.space.size:,}  "
          + "  ".join(f"{n}={var.space.sizes[n]:,}" for n in var.space.names))

    obs = parse_obs(args.obs, names, x_b)
    obs_t = obs.tensors()
    banner("OBSERVATIONS")
    for o in obs.obs:
        print(f"  {o.name:<12} (i={o.i}, j={o.j})  y={o.value:+.4f}  "
              f"Hx_b={x_b[0, o.i, o.j, o.channel]:+.4f}  "
              f"O-B={o.value - x_b[0, o.i, o.j, o.channel]:+.4f}  sigma_o={o.sigma}")

    # sanity: v = 0 reproduces the background exactly
    x0 = to_np(var.state(tf.zeros(var.space.size)))
    print(f"\nanchor check: max|x(0) - x_b| = {np.abs(x0 - x_b).max():.3e}")

    if not args.skip_gradtest:
        banner("GRADIENT (TAYLOR) TEST   ratio -> 1")
        gh, rows = var.gradient_test(obs_t, seed=args.seed)
        print(f"  g.h = {gh:.4e}")
        for a, r in rows:
            print(f"  alpha={a:8.0e}   ratio={r:.6f}")

    banner("MINIMIZE (L-BFGS-B)")
    v_a, res = var.minimize(obs_t, maxiter=args.maxiter)
    print(f"  {res.message}  nit={res.nit}  nfev={res.nfev}")

    x_a = to_np(var.state(tf.constant(v_a)))
    inc = x_a - x_b

    banner("ANALYSIS AT OBS")
    print(f"{'obs':<12}{'O-B':>10}{'O-A':>10}{'A-B':>10}{'diagB A-B':>12}{'ratio':>8}")
    for o in obs.obs:
        hb = x_b[0, o.i, o.j, o.channel]
        ha = x_a[0, o.i, o.j, o.channel]
        # reference: diagonal state-space B with sigma_b = 1 (normalized units)
        ref = (o.value - hb) / (1.0 + o.sigma ** 2)
        print(f"{o.name:<12}{o.value - hb:>+10.4f}{o.value - ha:>+10.4f}"
              f"{ha - hb:>+10.4f}{ref:>+12.4f}{(ha - hb) / ref if ref else 0:>8.3f}")

    banner("INCREMENT STRUCTURE")
    o = obs.obs[0]
    print(f"  rms(increment)            = {np.sqrt(np.mean(inc ** 2)):.3e}")
    print(f"  max|increment|            = {np.abs(inc).max():.3e}")
    print(f"  e-fold radius ({o.name})  = "
          f"{efold_radius(inc[0, ..., o.channel], o.i, o.j):.1f} grid pts")
    per_ch = np.sqrt(np.mean(inc[0] ** 2, axis=(0, 1)))
    print("  channels with largest increment rms:")
    for c in np.argsort(-per_ch)[:10]:
        nm = names[c] if names else f"ch{c:03d}"
        print(f"    {nm:<12} rms={per_ch[c]:.3e}  at obs={inc[0, o.i, o.j, c]:+.3e}")
    jb, jo = res.fun - var.history[-1][2], var.history[-1][2]
    print(f"  Jb={jb:.4e}  Jo={jo:.4e}  |v_a|={np.linalg.norm(v_a):.3e}")

    banner("WRITE")
    out = {k: hrrr[k] for k in hrrr.files}
    mi = out["model_input"].copy()
    mi[:1, ..., :n_state] = x_a.astype(mi.dtype)
    out["model_input"] = mi
    np.savez(args.out, **out)
    np.savez(args.out_inc, increment=inc, x_b=x_b, x_a=x_a,
             obs_idx=obs_t[0].numpy(), obs_val=obs_t[1].numpy(),
             obs_sigma=obs_t[2].numpy(), v_a=v_a,
             J=np.array([h[0] for h in var.history]))
    print("wrote", args.out, "and", args.out_inc)
    return 0


if __name__ == "__main__":
    sys.exit(main())
