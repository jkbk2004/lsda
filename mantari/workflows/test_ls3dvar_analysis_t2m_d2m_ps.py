#!/usr/bin/env python3
"""
Analysis-time LS-3DVar with T2M / D2M / station-pressure observations.

    background  x_b      = hrrr model_input (normalized)          -- NO forecast
    control     z        = encoder latent of the analysis input
    state map   x(z)     = x_b + unpad(refine(z) - refine(z_b))    (anchored)
    innovation  d        = H(x_b) - y                              (true O-B)
    cost        J(z)     = 1/2 |(z - z_b)/sigma_b|^2 + sum_k 1/2 |(H_k x(z) - y_k)/sigma_k|^2

Outer loops: z_b stays fixed; only the first guess moves to the previous
analysis.

Writes:
    <outdir>/analysis_t2m_d2m_ps.npz   hrrr npz with model_input[..., :138] = x_a
                                       (+ latent_analysis, latent_background)
    <outdir>/increment_t2m_d2m_ps.npz  x_a - x_b, latents
    <outdir>/lbfgs_history_outer_XX.csv, outer_loop_history_t2m_d2m_ps.csv

Run:
    python -m mantari.workflows.test_ls3dvar_analysis_t2m_d2m_ps
    python -m mantari.workflows.test_ls3dvar_analysis_t2m_d2m_ps \
        --sigma-b 1 3 10 30 100 --holdout 0.2

--control pca uses the structured B (latent_bmatrix.py): channel EOFs of the
background latent x Gaussian horizontal correlation of length L:
    python -m mantari.workflows.test_ls3dvar_analysis_t2m_d2m_ps \
        --control pca --nmodes 65 --corr-length 1 2 4 --sigma-b 1 3 10

--ps-sigma S (Pa) adds a direct, Gaussian-correlated PRES increment to the
control (hybrid). --ps-corr-length in model grid cells. With --control ps the
PRES block is the only control (latent untouched):
    python -m mantari.workflows.test_ls3dvar_analysis_t2m_d2m_ps \
        --control pca --corr-length 1 --sigma-b 10 --ps-sigma 40 --ps-corr-length 10

--block CH:SIGMA:L[:land] adds a direct Gaussian-correlated increment on channel CH
(T2M, D2M, PRES; SIGMA in K or Pa, L in model grid cells). Repeatable;
--ps-sigma S --ps-corr-length L is shorthand for --block PRES:S:L:
    --control pca ... --block T2M:1.0:40 --block D2M:1.5:40 --block PRES:40:10
    --control blocks --block T2M:1.0:40 ...      (no latent block)
    --block T2M:0.8:40:land    (amplitude x land fraction from hrrr npz LAND_raw)

--holdout F withholds a random fraction F of observation LOCATIONS (same
grid points removed for all variables). The minimization never sees them;
O-B -> O-A on the held-out set is the honest score for choosing sigma_b.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

import resnet  # noqa: E402

from mantari.common import TEST_CONFIG  # noqa: E402
from mantari.ls3dvar.analysis_input_builder import build_analysis_input  # noqa: E402
from mantari.ls3dvar.analysis_state_runtime_tf import AnalysisStateRuntimeTF  # noqa: E402
from mantari.ls3dvar.latent_extractor import extract_latent  # noqa: E402
from mantari.ls3dvar.observation_pipeline import load_observations  # noqa: E402
from mantari.ls3dvar.operators import (  # noqa: E402
    t2m_observation_operator,
    d2m_observation_operator,
    pres_observation_operator,
    station_height_offsets,
    make_station_pressure_operator,
)
from mantari.ls3dvar.objective_t2m_d2m_ps import compute_cost_t2m_d2m_ps  # noqa: E402
from mantari.ls3dvar.solver_t2m_d2m_ps import LS3DVARSolver  # noqa: E402
from mantari.ls3dvar.latent_bmatrix import (  # noqa: E402
    LatentBMatrix, ControlSpaceRuntime, HybridControlRuntime,
)
from mantari.ls3dvar.operators import (  # noqa: E402
    PRES_CHANNEL, PRES_STD, PRES_MEAN, T2M_CHANNEL, T2M_STD, D2M_CHANNEL, D2M_STD,
)
from mantari.ls3dvar.diagnostics import plot_convergence  # noqa: E402
from mantari.observations import SurfaceObservationSet  # noqa: E402
from mantari.station_mapper import build_station_indices  # noqa: E402

OUTER_LOOPS = 2
INNER_MAXITER = 40

CUSTOM_OBJECTS = {
    "CastLayer": resnet.CastLayer,
    "ChannelPoolAvg": resnet.ChannelPoolAvg,
    "ChannelSliceLayer": resnet.ChannelSliceLayer,
    "OutputMaskLayer": resnet.OutputMaskLayer,
    "RecomputeSubModel": resnet.RecomputeSubModel,
    "ReflectPadLayer": resnet.ReflectPadLayer,
    "SpatialGroupedLayer": resnet.SpatialGroupedLayer,
    "TimeCondLayer": resnet.TimeCondLayer,
    "UnpadLayer": resnet.UnpadLayer,
}

# variable name -> (operator, obs-dict key prefix)
VARIABLES = {
    "airTemperatureAt2M": (t2m_observation_operator, "t2m"),
    "dewPointTemperatureAt2M": (d2m_observation_operator, "d2m"),
    "stationPressure": (pres_observation_operator, "ps"),
}


def banner(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def obs_vectors(obs_list, sigma):
    y = tf.constant(np.array([o.value for o in obs_list], np.float32))
    s = tf.constant(np.full(len(obs_list), sigma, np.float32))
    return y, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigma-b", type=float, nargs="+", default=None,
                    help="one or more sigma_b values (default: config ls3dvar.sigma_b)")
    ap.add_argument("--holdout", type=float, default=0.2,
                    help="fraction of obs locations withheld for verification (0 = none)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outer", type=int, default=OUTER_LOOPS)
    ap.add_argument("--maxiter", type=int, default=INNER_MAXITER)
    ap.add_argument("--control", choices=["latent", "pca", "ps", "blocks"], default="latent",
                    help="latent: diagonal B on all latent values; pca: structured B")
    ap.add_argument("--nmodes", type=int, default=65, help="channel EOFs kept (pca)")
    ap.add_argument("--corr-length", type=float, nargs="+", default=[2.0],
                    help="horizontal correlation length(s), latent cells (pca)")
    ap.add_argument("--ps-sigma", type=float, default=0.0,
                    help="PRES background error std [Pa] for the hybrid PRES block (0 = off)")
    ap.add_argument("--config", default=None,
                    help="config yaml (default: $MANTARI_CONFIG or mantari/config/test.yaml)")
    ap.add_argument("--analysis-out", default=None,
                    help="also copy the (last) analysis npz to this path (for cycling)")
    ap.add_argument("--block", action="append", default=[],
                    help="CH:SIGMA:L[:land] direct state-space block (repeatable), "
                         "e.g. T2M:1.0:40 or T2M:0.8:40:land")
    ap.add_argument("--truth-npz", default=None,
                    help="independent gridded reference at the analysis time (e.g. HRRR "
                         "analysis npz): reports rms(x_b - truth) vs rms(x_a - truth)")
    ap.add_argument("--near-radius", type=int, default=10,
                    help="grid cells: 'near' = within this distance of an assimilated obs")
    ap.add_argument("--ps-corr-length", type=float, nargs="+", default=[10.0],
                    help="PRES correlation length(s) [model grid cells]")
    args = ap.parse_args()

    import os
    import shutil
    cfg_path = args.config or os.environ.get("MANTARI_CONFIG", str(TEST_CONFIG))
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    print(f"config: {cfg_path}")

    outdir = Path(cfg["outputs"]["directory"])
    outdir.mkdir(parents=True, exist_ok=True)
    obs_err_cfg = cfg["ls3dvar"]["observation_errors"]

    # ------------------------------------------------------------------
    # Background + latent (analysis time, denoise mode)
    # ------------------------------------------------------------------
    hrrr = np.load(cfg["hrrr_npz"], allow_pickle=True)
    gfs = np.load(cfg["gfs_npz"], allow_pickle=True)
    X, x_b = build_analysis_input(hrrr, gfs, lead_hour=1, diffusion_step=0)

    model = tf.keras.models.load_model(
        cfg["forecast_engine"]["model_path"],
        custom_objects=CUSTOM_OBJECTS, compile=False, safe_mode=False,
    )
    latent_b, state = extract_latent(model, X)
    latent_b = tf.convert_to_tensor(latent_b, tf.float32)

    runtime = AnalysisStateRuntimeTF(model, x_b, latent_b, state)

    banner("ANALYSIS-STATE RUNTIME CHECKS")
    print(f"x_b {x_b.shape}   latent {tuple(latent_b.shape)}")
    anchor = runtime.anchor_error(latent_b, state)
    gnorm = runtime.gradient_norm(latent_b, state)
    print(f"anchor   max|x(z_b) - x_b|  = {anchor:.3e}   (must be 0)")
    print(f"gradient |d<w,x(z)>/dz|     = {gnorm}        (must be > 0)")
    if anchor > 1e-5 or not gnorm:
        print("FAIL: runtime checks")
        return 2

    # ------------------------------------------------------------------
    # Observations, innovations against x_b, QC
    # ------------------------------------------------------------------
    obs = load_observations(cfg)
    obs_filter = obs["filter"]
    x_b_tf = tf.convert_to_tensor(x_b, tf.float32)

    height_corr = bool(cfg.get("observations", {}).get("pressure_height_correction", True))
    orog = np.asarray(hrrr["OROG_raw"], np.float32) if "OROG_raw" in hrrr.files else None
    if height_corr and orog is None:
        print("WARNING: no OROG_raw in hrrr npz -> pressure height correction disabled")
        height_corr = False

    def ps_operator(obs_list, iy, ix, verbose=False):
        """station-height corrected operator for this exact obs list / order"""
        dz, n_missing = station_height_offsets(obs_list, iy.numpy(), ix.numpy(), orog)
        if verbose:
            print(f"  height correction: dz = z_stn - z_model  "
                  f"mean={dz.mean():+.1f} m  rms={np.sqrt(np.mean(dz ** 2)):.1f} m  "
                  f"min={dz.min():+.1f}  max={dz.max():+.1f}  (no elevation: {n_missing})")
        return make_station_pressure_operator(dz), dz

    data = {}
    for var, (op, key) in VARIABLES.items():
        obs_list = obs[f"{key}_obs"]
        y, s = obs_vectors(obs_list, obs_err_cfg[var])
        dz = None
        if key == "ps" and height_corr:
            hx_nc = op(x_b_tf, obs[f"{key}_y"], obs[f"{key}_x"])
            print()
            print(f"stationPressure O-B without height correction: rms="
                  f"{rms((hx_nc - y).numpy()):.1f} Pa")
            op, dz = ps_operator(obs_list, obs[f"{key}_y"], obs[f"{key}_x"], verbose=True)
        hx = op(x_b_tf, obs[f"{key}_y"], obs[f"{key}_x"])
        innov = (hx - y).numpy()

        banner(f"{var}: O-B INNOVATIONS (n={len(obs_list)})")
        print(obs_filter.innovation_stats(innov))

        if obs_filter.enabled:
            kept = obs_filter.apply(var, obs_list, innov)
            if len(kept) != len(obs_list):
                yy, xx = build_station_indices(SurfaceObservationSet(kept), cfg["hrrr_npz"])
                obs[f"{key}_y"] = tf.constant(yy, tf.int32)
                obs[f"{key}_x"] = tf.constant(xx, tf.int32)
                obs_list = kept
                y, s = obs_vectors(obs_list, obs_err_cfg[var])
                if dz is not None:
                    op, dz = ps_operator(obs_list, obs[f"{key}_y"], obs[f"{key}_x"])
            print(f"after QC: {len(obs_list)}")

        data[key] = dict(y=y, s=s, iy=obs[f"{key}_y"], ix=obs[f"{key}_x"], op=op,
                         n=len(obs_list), dz=dz)

    # ------------------------------------------------------------------
    # Train / held-out split by grid location (shared across variables)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(args.seed)
    locs = sorted({(int(a), int(b)) for d in data.values()
                   for a, b in zip(d["iy"].numpy(), d["ix"].numpy())})
    n_hold = int(round(args.holdout * len(locs)))
    held = {locs[i] for i in rng.choice(len(locs), n_hold, replace=False)} if n_hold else set()

    def split(d, keep_held):
        m = np.array([((int(a), int(b)) in held) == keep_held
                      for a, b in zip(d["iy"].numpy(), d["ix"].numpy())], bool)
        sub = lambda t: tf.boolean_mask(t, m)
        op, dz = d["op"], d.get("dz")
        if dz is not None:                      # operator must follow the subset
            dz = dz[m]
            op = make_station_pressure_operator(dz)
        return dict(y=sub(d["y"]), s=sub(d["s"]), iy=sub(d["iy"]), ix=sub(d["ix"]),
                    op=op, n=int(m.sum()), dz=dz)

    train = {k: split(d, False) for k, d in data.items()}
    test = {k: split(d, True) for k, d in data.items()} if held else {}

    banner("OBSERVATION SPLIT")
    print(f"locations: {len(locs)}  held out: {len(held)}  (fraction {args.holdout}, seed {args.seed})")
    for k in data:
        print(f"  {k:4s} assimilated={train[k]['n']:5d}  held-out={test[k]['n'] if test else 0:5d}")

    def evaluate(x, subset):
        x = tf.convert_to_tensor(x, tf.float32)
        return {k: rms((d["op"](x, d["iy"], d["ix"]) - d["y"]).numpy()) if d["n"] else np.nan
                for k, d in subset.items()}

    fit_b_tr = evaluate(x_b, train)
    fit_b_te = evaluate(x_b, test) if test else {}

    # ------------------------------------------------------------------
    # sigma_b sweep; outer loops keep z_b fixed, first guess moves
    # ------------------------------------------------------------------
    sweep = []
    sigmas = args.sigma_b or [cfg["ls3dvar"]["sigma_b"]]
    lengths = args.corr_length if args.control == "pca" else [None]
    if args.control == "ps":                     # backward compatible alias
        args.control = "blocks"
    BLOCK_STD = {"T2M": (T2M_CHANNEL, T2M_STD), "D2M": (D2M_CHANNEL, D2M_STD),
                 "PRES": (PRES_CHANNEL, PRES_STD)}
    block_specs = []                              # list of (name, sigma_phys, [L...])
    land = None
    if "LAND_raw" in hrrr.files:
        land = np.clip(np.asarray(hrrr["LAND_raw"], np.float32), 0.0, 1.0)
    for spec in args.block:
        parts = spec.split(":")
        name, sig, L = parts[:3]
        masked = len(parts) > 3 and parts[3].lower() == "land"
        if name.upper() not in BLOCK_STD:
            raise SystemExit(f"--block {spec}: channel must be one of {list(BLOCK_STD)}")
        if masked and land is None:
            raise SystemExit("--block ...:land needs LAND_raw in the hrrr npz")
        block_specs.append((name.upper(), float(sig), float(L), masked))
    ps_on = bool(block_specs) or args.ps_sigma > 0
    if args.control == "blocks" and not ps_on:
        raise SystemExit("--control blocks needs at least one --block (or --ps-sigma)")
    if args.control == "latent" and ps_on:
        raise SystemExit("--block / --ps-sigma need --control pca or blocks")
    ps_lengths = args.ps_corr_length if args.ps_sigma > 0 else [None]
    if args.control == "blocks":
        sigmas = [0.0]

    # grid spacing (for reporting correlation lengths in km)
    lat, lon = np.deg2rad(hrrr["lats"]), np.deg2rad(hrrr["lons"])
    dx_km = float(np.median(6371.0 * np.hypot(np.diff(lat, axis=1)[:-1, :],
                                              np.cos(lat[:-1, :-1]) * np.diff(lon, axis=1)[:-1, :])))
    print(f"\nmodel grid spacing ~ {dx_km:.1f} km  (latent cell ~ {8 * dx_km:.0f} km)")

    truth = None
    if args.truth_npz:
        tz = np.load(args.truth_npz, allow_pickle=True)
        truth = np.asarray(tz["model_input"][..., :x_b.shape[-1]], np.float32)
        t_truth = str(tz["init_datetime"])
        if np.datetime64(t_truth.replace(" ", "T"), "h") != \
                np.datetime64(str(hrrr["init_datetime"]).replace(" ", "T"), "h"):
            print(f"WARNING: truth valid {t_truth} != analysis {hrrr['init_datetime']}")
        # distance (grid cells) to nearest assimilated obs location
        H, W = x_b.shape[1:3]
        yy, xx = np.mgrid[0:H, 0:W]
        pts = {(int(a), int(b)) for d in train.values()
               for a, b in zip(d["iy"].numpy(), d["ix"].numpy())}
        dist = np.full((H, W), np.inf)
        for a, b in pts:
            dist = np.minimum(dist, np.hypot(yy - a, xx - b))
        near = dist <= args.near_radius
        is_land = (np.asarray(hrrr["LAND_raw"]) > 0.5) if "LAND_raw" in hrrr.files \
            else np.ones_like(near)
        print(f"\ntruth: {args.truth_npz}  ({t_truth})")
        print(f"  near-obs region (<= {args.near_radius} cells ~ {args.near_radius * dx_km:.0f} km): "
              f"{100 * near.mean():.1f}% of grid   far-land {100 * (~near & is_land).mean():.1f}%   "
              f"far-sea {100 * (~near & ~is_land).mean():.1f}%")
        bg_minus_truth = {}

    TRUTH_VARS = (("T2M", T2M_CHANNEL, T2M_STD, "K"), ("D2M", D2M_CHANNEL, D2M_STD, "K"),
                  ("PRES", PRES_CHANNEL, PRES_STD, "Pa"))

    bmats = {}
    combos = [(L, sb, Lps) for L in lengths for sb in sigmas for Lps in ps_lengths]

    for L, sigma_b, Lps in combos:
        bmat = None
        if args.control == "pca":
            if L not in bmats:
                bmats[L] = LatentBMatrix(latent_b.numpy(), args.nmodes, L)
                banner(f"STRUCTURED B: {bmats[L].summary()}  (~{8 * L * dx_km:.0f} km)")
            bmat = bmats[L]

        if ps_on:
            blocks = [(BLOCK_STD[n][0], sg / BLOCK_STD[n][1], Lb, n + ("@land" if mk else ""))
                      + ((land,) if mk else ()) for n, sg, Lb, mk in block_specs]
            if args.ps_sigma > 0:
                blocks.append((PRES_CHANNEL, args.ps_sigma / PRES_STD, Lps, "PRES"))
            cs = HybridControlRuntime(runtime, bmat, latent_b, sigma_b, blocks,
                                      x_b.shape[1:3], x_b.shape[-1])
            ctrl_b = tf.zeros(cs.control_shape, tf.float32)
            std_of = lambda n: BLOCK_STD[n.split("@")[0]][1]
            btag = "_".join(f"{n.replace('@', '-')}{sg * std_of(n):g}L{Lb:g}"
                            for _, sg, Lb, n, *_ in blocks)
            tag = (f"pca_L{L:g}_sb{sigma_b:g}_" if bmat is not None else "") + btag
            print(f"\nHYBRID: latent block={cs.n_z:,}  state blocks={len(blocks)} x {cs.n_blk:,}")
            for _, sg, Lb, n, *_ in blocks:
                print(f"  {n:10s} sigma={sg * std_of(n):g} {'Pa' if n == 'PRES' else 'K'}  "
                      f"L={Lb:g} cells (~{Lb * dx_km:.0f} km)")
        elif args.control == "pca":
            cs = ControlSpaceRuntime(runtime, bmat, latent_b, sigma_b)
            ctrl_b = tf.zeros(bmat.control_shape, tf.float32)
            tag = f"pca_L{L:g}_sb{sigma_b:g}"
        else:
            cs = runtime
            ctrl_b = latent_b
            tag = f"sb{sigma_b:g}"

        solver = LS3DVARSolver(cs)
        ctrl_sigma = sigma_b if args.control == "latent" else 1.0
        to_latent = cs.to_latent if hasattr(cs, "to_latent") else (lambda c: c)
        sb_dir = outdir / tag
        sb_dir.mkdir(parents=True, exist_ok=True)
        first_guess = ctrl_b

        for outer in range(args.outer):
            banner(f"{tag}   OUTER LOOP {outer}")
            ctrl_a, result, inner = solver.solve_t2m_d2m_ps(
                latent_background=ctrl_b,
                latent_first_guess=first_guess,
                state=state,
                t2m_obs_y=train["t2m"]["iy"], t2m_obs_x=train["t2m"]["ix"],
                t2m_y_obs=train["t2m"]["y"], t2m_sigma_obs=train["t2m"]["s"],
                d2m_obs_y=train["d2m"]["iy"], d2m_obs_x=train["d2m"]["ix"],
                d2m_y_obs=train["d2m"]["y"], d2m_sigma_obs=train["d2m"]["s"],
                ps_obs_y=train["ps"]["iy"], ps_obs_x=train["ps"]["ix"],
                ps_y_obs=train["ps"]["y"], ps_sigma_obs=train["ps"]["s"],
                sigma_b=ctrl_sigma,
                t2m_operator=t2m_observation_operator,
                d2m_operator=d2m_observation_operator,
                pres_operator=train["ps"]["op"],
                objective_function=compute_cost_t2m_d2m_ps,
                max_iters=args.maxiter,
            )
            pd.DataFrame(inner).to_csv(sb_dir / f"lbfgs_history_outer_{outer:02d}.csv", index=False)
            plot_convergence(inner, sb_dir, outer)
            first_guess = ctrl_a

        latent_a = to_latent(ctrl_a)
        x_a = cs.forecast_only(ctrl_a, state).numpy()       # includes PRES block
        inc = x_a - x_b
        dz = (latent_a - latent_b).numpy()
        fit_a_tr = evaluate(x_a, train)
        fit_a_te = evaluate(x_a, test) if test else {}

        banner(f"{tag}: O-B -> O-A rms")
        dps = inc[..., PRES_CHANNEL] * PRES_STD
        row = {"control": args.control + ("+blocks" if ps_on and args.control != "blocks" else ""),
               "blocks": ";".join(args.block) + (f";PRES:{args.ps_sigma:g}:{Lps:g}" if args.ps_sigma > 0 else ""),
               "corr_length": L, "sigma_b": sigma_b,
               "ps_sigma": args.ps_sigma if ps_on else 0.0, "ps_corr_length": Lps,
               "ps_increment_rms_pa": rms(dps), "ps_increment_max_pa": float(np.abs(dps).max()), "latent_increment_rms": rms(dz),
               "state_increment_rms": rms(inc), "state_increment_max": float(np.abs(inc).max()),
               "Jb": inner[-1]["Jb"], "Jobs": inner[-1]["Jobs"]}
        for k in data:
            imp_tr = 100 * (fit_b_tr[k] - fit_a_tr[k]) / fit_b_tr[k]
            line = (f"  {k:4s} assimilated: {fit_b_tr[k]:9.4f} -> {fit_a_tr[k]:9.4f} "
                    f"({imp_tr:+6.2f}%)")
            row[f"{k}_train_impr_pct"] = imp_tr
            if test and test[k]["n"]:
                imp_te = 100 * (fit_b_te[k] - fit_a_te[k]) / fit_b_te[k]
                line += f"   held-out: {fit_b_te[k]:9.4f} -> {fit_a_te[k]:9.4f} ({imp_te:+6.2f}%)"
                row[f"{k}_heldout_impr_pct"] = imp_te
            print(line)
        print(f"  latent increment rms = {rms(dz):.4e}   state increment rms = {rms(inc):.4e} "
              f"sigma   max = {np.abs(inc).max():.4e}")
        print(f"  PRES increment rms = {rms(dps):.1f} Pa   max = {np.abs(dps).max():.1f} Pa")

        # domain-mean O-A bias (does the analysis remove the background bias?)
        for k in data:
            d_ = data[k]
            ob = (d_["op"](tf.constant(x_b), d_["iy"], d_["ix"]) - d_["y"]).numpy()
            oa = (d_["op"](tf.constant(x_a), d_["iy"], d_["ix"]) - d_["y"]).numpy()
            print(f"  {k:4s} mean(H x - y): background {ob.mean():+8.3f}   analysis {oa.mean():+8.3f}")

        if truth is not None:
            print(f"  vs TRUTH   rms(bg-truth) -> rms(an-truth)   "
                  f"[all | near obs | far-land | far-sea]")
            for name, ch, sd, unit in TRUTH_VARS:
                eb = (x_b[0, ..., ch] - truth[0, ..., ch]) * sd
                ea = (x_a[0, ..., ch] - truth[0, ..., ch]) * sd
                parts = []
                for m in (np.ones_like(near), near, ~near & is_land, ~near & ~is_land):
                    if not m.any():
                        parts.append((np.nan, np.nan, np.nan))
                        continue
                    rb, ra = rms(eb[m]), rms(ea[m])
                    parts.append((rb, ra, 100 * (rb - ra) / rb if rb else 0.0))
                print(f"    {name:4s} " + "  |  ".join(
                    f"{rb:7.3f}->{ra:7.3f} ({imp:+5.2f}%)" for rb, ra, imp in parts) + f"  {unit}")
                row[f"truth_{name}_all_impr_pct"] = parts[0][2]
                row[f"truth_{name}_near_impr_pct"] = parts[1][2]
                row[f"truth_{name}_farland_impr_pct"] = parts[2][2]
                row[f"truth_{name}_farsea_impr_pct"] = parts[3][2]
        sweep.append(row)

        out = {k: hrrr[k] for k in hrrr.files}
        mi = out["model_input"].copy()
        mi[:1, ..., :x_b.shape[-1]] = x_a.astype(mi.dtype)
        out["model_input"] = mi
        out["latent_analysis"] = latent_a.numpy()
        out["latent_background"] = latent_b.numpy()
        np.savez(sb_dir / "analysis_t2m_d2m_ps.npz", **out)
        if args.analysis_out:
            Path(args.analysis_out).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(sb_dir / "analysis_t2m_d2m_ps.npz", args.analysis_out)
            print(f"analysis -> {args.analysis_out}")
        np.savez(sb_dir / "increment_t2m_d2m_ps.npz", increment=inc, x_b=x_b, x_a=x_a,
                 latent_b=latent_b.numpy(), latent_a=latent_a.numpy())

    df = pd.DataFrame(sweep)
    df.to_csv(outdir / "sigma_b_sweep.csv", index=False)
    banner("SIGMA_B SWEEP  (choose by HELD-OUT improvement)")
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nwrote {outdir / 'sigma_b_sweep.csv'} and {outdir}/sb*/analysis_t2m_d2m_ps.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
