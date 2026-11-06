#!/usr/bin/env python3
"""
Verify one or more model states (hrrr-npz format, normalized model_input)
against observations and an optional gridded reference, at the state's
valid time (init_datetime of the npz).

    obs  : T2M, D2M, station pressure (height-corrected), +/- window, nearest
    truth: rms(state - truth) for T2M / D2M / PRES on all / land / sea

    python -m mantari.workflows.verify_state \
        --state an=cycles/20260811T00Z/fcst_an_f01.npz bg=cycles/20260811T00Z/fcst_bg_f01.npz \
        --obs-root /home/jonggyunkim/runs/s3/HRRRCast-live/obsdb \
        --truth-npz /home/jonggyunkim/runs/s3/HRRRCast-live/reference/hrrr_ana/20260811T01Z/hrrr_20260811_01.npz \
        --csv cycles/verification.csv --meta cycle=20260811T00Z lead=1
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from mantari.observation_provider import ObservationProvider  # noqa: E402
from mantari.observations import SurfaceObservationSet  # noqa: E402
from mantari.station_mapper import build_station_indices  # noqa: E402
from mantari.ls3dvar.observation_time import apply_time_window  # noqa: E402
from mantari.ls3dvar.operators import (  # noqa: E402
    t2m_observation_operator, d2m_observation_operator,
    station_height_offsets, make_station_pressure_operator,
    T2M_CHANNEL, T2M_STD, D2M_CHANNEL, D2M_STD, PRES_CHANNEL, PRES_STD,
)

VARS = {
    "airTemperatureAt2M": "T2M",
    "dewPointTemperatureAt2M": "D2M",
    "stationPressure": "PS",
}


def rms(a):
    a = np.asarray(a, np.float64)
    return float(np.sqrt(np.mean(a ** 2))) if a.size else np.nan


def valid_time(npz):
    return np.datetime64(str(npz["init_datetime"]).replace(" ", "T"), "s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", nargs="+", required=True, help="label=path.npz ...")
    ap.add_argument("--obs-root", required=True, help="obsdb root (<type>/<YYYYMMDDTHHZ>/*.nc4)")
    ap.add_argument("--obs-types", nargs="+", default=["asos", "tempest", "grenade"])
    ap.add_argument("--half-width-minutes", type=float, default=30)
    ap.add_argument("--truth-npz", default=None)
    ap.add_argument("--csv", default=None, help="append rows to this CSV")
    ap.add_argument("--meta", nargs="*", default=[], help="key=value columns added to CSV rows")
    args = ap.parse_args()

    states = {}
    for item in args.state:
        label, path = item.split("=", 1)
        states[label] = (path, np.load(path, allow_pickle=True))
    first_path, first = next(iter(states.values()))
    t_valid = valid_time(first)
    for label, (path, d) in states.items():
        if valid_time(d) != t_valid:
            raise SystemExit(f"{label}: valid {valid_time(d)} != {t_valid}")
    sv = str(t_valid)                                   # 2026-08-11T01:00:00
    cyc = f"{sv[0:4]}{sv[5:7]}{sv[8:10]}T{sv[11:13]}Z"
    meta = dict(m.split("=", 1) for m in args.meta)
    meta["valid"] = cyc

    # ---- observations at the valid time -----------------------------------
    provider = ObservationProvider()
    obs = []
    for typ in args.obs_types:
        d = Path(args.obs_root) / typ / cyc
        if d.is_dir():
            obs += provider.from_ioda_directory(str(d), typ).observations
        else:
            print(f"  (no {d})")
    cfg = {"observations": {"time_window": {"enabled": True,
                                            "half_width_minutes": args.half_width_minutes,
                                            "thinning": "nearest"}}}
    obs = apply_time_window(obs, t_valid, cfg)
    orog = np.asarray(first["OROG_raw"], np.float32) if "OROG_raw" in first.files else None

    groups = {}
    for var, short in VARS.items():
        lst = [o for o in obs if o.variable == var]
        if not lst:
            continue
        iy, ix = build_station_indices(SurfaceObservationSet(lst), first_path)
        iy, ix = tf.constant(iy, tf.int32), tf.constant(ix, tf.int32)
        y = np.array([o.value for o in lst], np.float32)
        if short == "PS":
            if orog is None:
                continue
            dz, _ = station_height_offsets(lst, iy.numpy(), ix.numpy(), orog)
            op = make_station_pressure_operator(dz)
        else:
            op = t2m_observation_operator if short == "T2M" else d2m_observation_operator
        groups[short] = (op, iy, ix, y)

    truth = None
    if args.truth_npz:
        tz = np.load(args.truth_npz, allow_pickle=True)
        if valid_time(tz) != t_valid:
            print(f"WARNING truth valid {valid_time(tz)} != {t_valid}")
        truth = np.asarray(tz["model_input"][0], np.float32)
        land = (np.asarray(first["LAND_raw"]) > 0.5) if "LAND_raw" in first.files \
            else np.ones(truth.shape[:2], bool)

    # ---- table ------------------------------------------------------------
    print()
    print("=" * 96)
    print(f"VERIFICATION  valid {cyc}  " + "  ".join(f"{k}={v}" for k, v in meta.items() if k != "valid"))
    print("=" * 96)
    hdr = f"{'state':8s} {'var':4s} {'n':>4s} {'O-F bias':>10s} {'O-F rms':>10s}"
    if truth is not None:
        hdr += f" {'truth all':>10s} {'land':>8s} {'sea':>8s}"
    print(hdr)

    rows = []
    for label, (path, d) in states.items():
        x = np.asarray(d["model_input"][..., :truth.shape[-1] if truth is not None else 138],
                       np.float32)
        x_tf = tf.convert_to_tensor(x)
        for short in ("T2M", "D2M", "PS"):
            row = {**meta, "state": label, "var": short, "n": 0, "bias": np.nan, "rms": np.nan,
                   "truth_all": np.nan, "truth_land": np.nan, "truth_sea": np.nan, "path": path}
            line = f"{label:8s} {short:4s}"
            if short in groups:
                op, iy, ix, y = groups[short]
                hx = op(x_tf, iy, ix).numpy()
                dif = hx - y
                row.update(n=len(y), bias=float(dif.mean()), rms=rms(dif))
                line += f" {len(y):4d} {dif.mean():+10.3f} {rms(dif):10.3f}"
            else:
                line += f" {'-':>4s} {'-':>10s} {'-':>10s}"
            if truth is not None:
                ch, sd = {"T2M": (T2M_CHANNEL, T2M_STD), "D2M": (D2M_CHANNEL, D2M_STD),
                          "PS": (PRES_CHANNEL, PRES_STD)}[short]
                e = (x[0, ..., ch] - truth[..., ch]) * sd
                ta, tl, ts = rms(e), rms(e[land]), rms(e[~land])
                row.update(truth_all=ta, truth_land=tl, truth_sea=ts)
                line += f" {ta:10.3f} {tl:8.3f} {ts:8.3f}"
            print(line)
            rows.append(row)

    if args.csv:
        p = Path(args.csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        keys = list(rows[0].keys())
        new = not p.exists()
        if not new:
            with open(p) as f:
                keys = next(csv.reader(f))
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore", restval="")
            if new:
                w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nappended {len(rows)} rows -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
