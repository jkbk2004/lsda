#!/usr/bin/env python3
"""
plot_ls3dvar_cycling.py — post-processing plots for HRRRCast LS-3DVar cycling

Standalone: numpy, pandas, matplotlib, PyYAML (+ netCDF4 only for obs overlays).
Reads the outputs of cycle_ls3dvar.sh directly (npz states in normalized model_input units).

    python plot_ls3dvar_cycling.py plot_ls3dvar.yaml
    python plot_ls3dvar_cycling.py plot_ls3dvar.yaml --cycles 20260811T00Z --only increment

Plots (each switchable in the yaml):
  increment        per cycle:        background | analysis | increment (+ O-B at stations)
  forecast_impact  per cycle, lead:  fcst bg | fcst an | an-bg | error reduction vs reference
  verification     from verification.csv: rms vs lead (obs & reference), impr% bars, per-cycle series
  spectra          per cycle:        radial spectrum of the increment and of an-bg at each lead
                                     (how much of the increment survives, by scale)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# physical conversion for normalized channels (mantari/ls3dvar/operators.py);
# extend in the yaml under norm_stats: {NAME: [mean, std, unit]}
NORM_STATS = {
    "T2M": (288.07220458984375, 8.021387, "K"),
    "D2M": (281.51956, 8.593886, "K"),
    "PRES": (96069.5, 571.6757, "Pa"),
    "MSLMA": (99621.234, 617.72125, "Pa"),
}

OBS_VAR = {"T2M": "airTemperatureAt2M", "D2M": "dewPointTemperatureAt2M"}


# =============================================================================
# helpers
# =============================================================================

def channel_names(npz):
    pl = [str(v) for v in npz["pl_vars"]]
    lv = [str(int(float(l))) for l in npz["levels"]]
    return [f"{v}_{l}" for v in pl for l in lv] + [str(v) for v in npz["sfc_vars"]]


class Grid:
    def __init__(self, npz):
        self.lat = np.asarray(npz["lats"], np.float64)
        self.lon = ((np.asarray(npz["lons"], np.float64) + 180.0) % 360.0) - 180.0
        self.land = np.asarray(npz["LAND_raw"]) > 0.5 if "LAND_raw" in npz.files else None
        self.orog = np.asarray(npz["OROG_raw"], np.float64) if "OROG_raw" in npz.files else None
        self.names = channel_names(npz)

    def channel(self, name):
        if name not in self.names:
            near = [n for n in self.names if n.split("_")[0] in name or name[:3] in n][:12]
            raise KeyError(f"{name} not in npz channels; similar: {near}; surface vars: "
                           f"{[n for n in self.names if '_' not in n]}")
        return self.names.index(name)

    def nearest(self, lat, lon):
        """nearest grid index for station lat/lon (brute force; few hundred obs)"""
        lon = ((np.asarray(lon) + 180.0) % 360.0) - 180.0
        coslat = np.cos(np.deg2rad(self.lat.mean()))
        flat_lat, flat_lon = self.lat.ravel(), self.lon.ravel()
        idx = [np.argmin((flat_lat - a) ** 2 + ((flat_lon - b) * coslat) ** 2)
               for a, b in zip(lat, lon)]
        return np.unravel_index(np.array(idx), self.lat.shape)


class States:
    """lazy loader of npz states; returns fields in physical units when known"""

    def __init__(self, stats):
        self.cache = {}
        self.stats = stats

    def npz(self, path):
        path = str(path)
        if path not in self.cache:
            self.cache[path] = np.load(path, allow_pickle=True)
        return self.cache[path]

    wanted = set()          # channels pulled out together whenever a file is read
    chan = {}

    def clear(self):
        self.chan.clear()
        self.cache.clear()

    def field(self, path, grid, name):
        key = (str(path), name)
        if key not in self.chan:
            # model_input is decompressed in full on every access -> read once, keep wanted channels
            mi = self.npz(path)["model_input"]
            for n in self.wanted | {name}:
                self.chan[(str(path), n)] = np.asarray(mi[0, ..., grid.channel(n)], np.float32)
            del mi
        x = self.chan[key].astype(np.float64)
        if name in self.stats:
            mu, sd, unit = self.stats[name]
            return x * sd + mu, unit, sd
        return x, "σ (normalized)", 1.0


def decorate(ax, grid, cfg):
    if grid.land is not None and cfg.get("coastline", True):
        ax.contour(grid.lon, grid.lat, grid.land.astype(float), levels=[0.5],
                   colors="k", linewidths=0.6)
    if grid.orog is not None and cfg.get("terrain_contours", True):
        ax.contour(grid.lon, grid.lat, grid.orog, levels=cfg.get("terrain_levels", [500, 1000, 1500, 2000]),
                   colors="0.35", linewidths=0.3, alpha=0.6)
    ax.set_xlim(grid.lon.min(), grid.lon.max())
    ax.set_ylim(grid.lat.min(), grid.lat.max())
    ax.set_aspect(1.0 / np.cos(np.deg2rad(grid.lat.mean())))
    ax.tick_params(labelsize=8)


def panel(ax, grid, f, title, cfg, cmap="viridis", vmin=None, vmax=None, unit=""):
    im = ax.pcolormesh(grid.lon, grid.lat, f, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    decorate(ax, grid, cfg)
    ax.set_title(title, fontsize=10)
    cb = plt.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(unit, fontsize=8)
    return im


def sym_lim(*fields, pct=99):
    a = np.concatenate([np.abs(f[np.isfinite(f)]).ravel() for f in fields])
    v = np.percentile(a, pct) if a.size else 1.0
    return v if v > 0 else 1.0


def read_obs(obs_root, obs_types, cyc, var, half_width_min=30):
    """station obs for one variable from obsdb/<type>/<cyc>/*.nc4 (needs netCDF4)"""
    try:
        import netCDF4 as nc
    except ImportError:
        return None
    t0 = np.datetime64(f"{cyc[0:4]}-{cyc[4:6]}-{cyc[6:8]}T{cyc[9:11]}:00:00", "s")
    lats, lons, vals = [], [], []
    for typ in obs_types:
        for f in sorted(Path(obs_root, typ, cyc).glob("*.nc4")):
            with nc.Dataset(f) as ds:
                ds.set_auto_mask(False)
                if "ObsValue" not in ds.groups or var not in ds["ObsValue"].variables:
                    continue
                v = ds["ObsValue"][var][:].astype(np.float64)
                la = ds["MetaData"]["latitude"][:].astype(np.float64)
                lo = ds["MetaData"]["longitude"][:].astype(np.float64)
                ok = np.isfinite(v) & (np.abs(v) < 1e30) & (v > 150) & (v < 350)
                if "dateTime" in ds["MetaData"].variables:
                    t = ds["MetaData"]["dateTime"][:].astype(np.int64)
                    dt = np.abs(t - t0.astype(np.int64))
                    ok &= dt <= half_width_min * 60
                lats.append(la[ok]); lons.append(lo[ok]); vals.append(v[ok])
    if not lats:
        return None
    return np.concatenate(lats), np.concatenate(lons), np.concatenate(vals)


def radial_spectrum(f):
    f = np.nan_to_num(f - np.nanmean(f))
    ny, nx = f.shape
    p = np.abs(np.fft.fft2(f)) ** 2
    ky, kx = np.meshgrid(np.fft.fftfreq(ny) * ny, np.fft.fftfreq(nx) * nx, indexing="ij")
    kr = np.sqrt(kx ** 2 + ky ** 2).astype(int)
    spec = np.bincount(kr.ravel(), weights=p.ravel())
    cnt = np.maximum(np.bincount(kr.ravel()), 1)
    return np.arange(len(spec)), spec / cnt


def savefig(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("  saved", path)


# =============================================================================
# plots
# =============================================================================

def plot_increment(cfg, st, grid, cyc, cdir, ref_dir, out):
    for name in cfg["variables"]:
        bg, unit, _ = st.field(cdir / "background.npz", grid, name)
        an, _, _ = st.field(cdir / "analysis.npz", grid, name)
        inc = an - bg
        fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
        lo, hi = np.nanpercentile(np.r_[bg.ravel(), an.ravel()], [1, 99])
        panel(axs[0], grid, bg, "Background (F01)", cfg, vmin=lo, vmax=hi, unit=unit)
        panel(axs[1], grid, an, "LS-3DVar analysis", cfg, vmin=lo, vmax=hi, unit=unit)
        lim = sym_lim(inc)
        panel(axs[2], grid, inc, f"Increment (an − bg)  rms={np.sqrt(np.nanmean(inc ** 2)):.3g}",
              cfg, cmap="RdBu_r", vmin=-lim, vmax=lim, unit=unit)

        if cfg["plots"].get("obs_overlay", True) and name in OBS_VAR:
            obs = read_obs(cfg["obsdb_root"], cfg["obs_types"], cyc, OBS_VAR[name])
            if obs is not None:
                la, lo_, y = obs
                iy, ix = grid.nearest(la, lo_)
                omb = y - bg[iy, ix]
                sc = axs[2].scatter(lo_, la, c=omb, cmap="RdBu_r", vmin=-lim * 3, vmax=lim * 3,
                                    s=22, edgecolors="k", linewidths=0.4, zorder=5)
                cb = plt.colorbar(sc, ax=axs[2], shrink=0.8, location="left", pad=0.08)
                cb.set_label("O−B at stations", fontsize=8)
        fig.suptitle(f"LS-3DVar analysis increment — {name} — {cyc}", fontsize=14, fontweight="bold")
        savefig(fig, out / cyc / f"increment_{name}.png", cfg["dpi"])


def plot_forecast_impact(cfg, st, grid, cyc, cdir, ref_dir, out):
    t = pd.Timestamp(f"{cyc[:8]} {cyc[9:11]}:00")
    for L in cfg["leads"]:
        fa, fb = cdir / f"fcst_an_f{L:02d}.npz", cdir / f"fcst_bg_f{L:02d}.npz"
        if not (fa.exists() and fb.exists()):
            continue
        v = t + pd.Timedelta(hours=L)
        vcyc, vtag = v.strftime("%Y%m%dT%HZ"), v.strftime("%Y%m%d_%H")
        ref = Path(ref_dir) / vcyc / f"hrrr_{vtag}.npz"
        for name in cfg["variables"]:
            b, unit, _ = st.field(fb, grid, name)
            a, _, _ = st.field(fa, grid, name)
            d = a - b
            ncol = 4 if ref.exists() else 3
            fig, axs = plt.subplots(1, ncol, figsize=(6 * ncol, 5.5))
            lo, hi = np.nanpercentile(np.r_[b.ravel(), a.ravel()], [1, 99])
            panel(axs[0], grid, b, f"Without LS-3DVar (F{L:02d})", cfg, vmin=lo, vmax=hi, unit=unit)
            panel(axs[1], grid, a, f"With LS-3DVar (F{L:02d})", cfg, vmin=lo, vmax=hi, unit=unit)
            lim = sym_lim(d)
            panel(axs[2], grid, d, f"Difference (with − without)  rms={np.sqrt(np.nanmean(d ** 2)):.3g}",
                  cfg, cmap="RdBu_r", vmin=-lim, vmax=lim, unit=unit)
            if ref.exists():
                r, _, _ = st.field(ref, grid, name)
                red = np.abs(b - r) - np.abs(a - r)
                eb, ea = np.sqrt(np.nanmean((b - r) ** 2)), np.sqrt(np.nanmean((a - r) ** 2))
                lim2 = sym_lim(red)
                panel(axs[3], grid, red,
                      f"Error reduction vs HRRR ana (blue = better)\n"
                      f"rms {eb:.3g} → {ea:.3g} ({100 * (eb - ea) / eb:+.1f}%)",
                      cfg, cmap="RdBu", vmin=-lim2, vmax=lim2, unit=unit)
            fig.suptitle(f"Forecast impact — {name} — cycle {cyc}, F{L:02d} valid {vcyc}",
                         fontsize=14, fontweight="bold")
            savefig(fig, out / cyc / f"impact_{name}_f{L:02d}.png", cfg["dpi"])


def plot_spectra(cfg, st, grid, cyc, cdir, ref_dir, out):
    for name in cfg["variables"]:
        bg, unit, _ = st.field(cdir / "background.npz", grid, name)
        an, _, _ = st.field(cdir / "analysis.npz", grid, name)
        k, s0 = radial_spectrum(an - bg)
        dx = cfg.get("grid_km", 3.0)
        n = min(grid.lat.shape)
        lam = np.where(k > 0, n * dx / np.maximum(k, 1), np.nan)
        fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
        axs[0].loglog(lam[1:], s0[1:], "k", lw=2, label="increment (lead 0)")
        for L in cfg["leads"]:
            fa, fb = cdir / f"fcst_an_f{L:02d}.npz", cdir / f"fcst_bg_f{L:02d}.npz"
            if not (fa.exists() and fb.exists()):
                continue
            a, _, _ = st.field(fa, grid, name)
            b, _, _ = st.field(fb, grid, name)
            _, sL = radial_spectrum(a - b)
            axs[0].loglog(lam[1:], sL[1:], label=f"an − bg F{L:02d}")
            axs[1].semilogx(lam[1:], np.sqrt(sL[1:] / np.maximum(s0[1:], 1e-30)), label=f"F{L:02d}")
        for ax in axs:
            ax.invert_xaxis()
            ax.set_xlabel("wavelength [km]")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=8)
        axs[0].set_ylabel(f"power [{unit}²]")
        axs[0].set_title("Spectrum of increment and forecast difference")
        axs[1].axhline(1.0, color="k", ls="--", lw=0.8)
        axs[1].set_ylabel("amplitude ratio  √(P_F / P_0)")
        axs[1].set_title("Increment retention by scale (1 = kept, 0 = lost)")
        fig.suptitle(f"Scale-dependent retention — {name} — {cyc}", fontsize=14, fontweight="bold")
        savefig(fig, out / cyc / f"spectra_{name}.png", cfg["dpi"])


def truth_rows(cfg, st, grid, cyc, cdir, ref_dir):
    """rms/bias of extra variables vs the HRRR analysis at valid time (computed from npz, not the csv)"""
    rows = []
    t = pd.Timestamp(f"{cyc[:8]} {cyc[9:11]}:00")
    pairs = [(0, cdir / "background.npz", cdir / "analysis.npz")] + \
            [(L, cdir / f"fcst_bg_f{L:02d}.npz", cdir / f"fcst_an_f{L:02d}.npz") for L in cfg["leads"]]
    for L, fb, fa in pairs:
        v = t + pd.Timedelta(hours=L)
        ref = Path(ref_dir) / v.strftime("%Y%m%dT%HZ") / f"hrrr_{v.strftime('%Y%m%d_%H')}.npz"
        if not (fb.exists() and fa.exists() and ref.exists()):
            continue
        for name in cfg["truth_vars"]:
            r, unit, _ = st.field(ref, grid, name)
            for s, f in (("bg", fb), ("an", fa)):
                e = st.field(f, grid, name)[0] - r
                row = dict(cycle=cyc, lead=L, state=s, var=name, unit=unit,
                           bias=float(np.nanmean(e)), rms=float(np.sqrt(np.nanmean(e ** 2))))
                if grid.land is not None:
                    row["rms_land"] = float(np.sqrt(np.nanmean(e[grid.land] ** 2)))
                    row["rms_sea"] = float(np.sqrt(np.nanmean(e[~grid.land] ** 2)))
                rows.append(row)
    print(f"  truth stats for {cfg['truth_vars']}: {len(rows)} rows")
    return rows


def lead_panel(ax, m, title, unit, leads):
    for s, sty in (("bg", dict(color="tab:gray", marker="o", label="without LS-3DVar")),
                   ("an", dict(color="tab:blue", marker="s", label="with LS-3DVar"))):
        if s in m:
            ax.plot(m.index, m[s], lw=2, **sty)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("lead [h]")
    ax.set_ylabel(unit)
    ax.set_xticks(leads)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


def plot_verification(cfg, out, extra=None):
    csv = Path(cfg["experiment_dir"]) / "verification.csv"
    if not csv.exists():
        print(f"  (no {csv})")
        return
    d = pd.read_csv(csv)
    d["lead"] = d["lead"].astype(int)
    d = d.drop_duplicates(["cycle", "lead", "state", "var"], keep="last")
    if cfg.get("cycles"):
        d = d[d["cycle"].isin(cfg["cycles"])]
    vars_ = [v for v in ("T2M", "D2M", "PS") if v in d["var"].unique()]
    units = {"T2M": "K", "D2M": "K", "PS": "Pa"}
    ncyc = d["cycle"].nunique()

    # rms vs lead
    xv = list(extra["var"].unique()) if extra is not None and len(extra) else []
    nrow, ncol = (3 if xv else 2), max(len(vars_), len(xv))
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 4.25 * nrow), squeeze=False)
    for j, v in enumerate(vars_):
        dv = d[d["var"] == v]
        for i, (col, lab) in enumerate((("rms", "O−F rms vs observations"),
                                        ("truth_all", "rms vs HRRR analysis"))):
            m = dv.pivot_table(index="lead", columns="state", values=col, aggfunc="mean")
            lead_panel(axs[i, j], m, f"{v}: {lab}", units[v], sorted(dv["lead"].unique()))
    for j, v in enumerate(xv):
        dv = extra[extra["var"] == v]
        m = dv.pivot_table(index="lead", columns="state", values="rms", aggfunc="mean")
        lead_panel(axs[2, j], m, f"{v}: rms vs HRRR analysis", dv["unit"].iloc[0], sorted(dv["lead"].unique()))
    for i in range(nrow):                         # hide unused panels
        for j in range(ncol):
            if not axs[i, j].has_data():
                axs[i, j].set_visible(False)
    fig.suptitle(f"LS-3DVar forecast impact — mean over {ncyc} cycles", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    savefig(fig, out / "verification_rms_vs_lead.png", cfg["dpi"])

    # improvement bars
    def bars(ax, dd, col, vlist, title):
        leads = sorted(dd["lead"].unique())
        w = 0.8 / max(len(vlist), 1)
        for j, v in enumerate(vlist):
            m = dd[dd["var"] == v].pivot_table(index="lead", columns="state", values=col, aggfunc="mean")
            imp = 100 * (m["bg"] - m["an"]) / m["bg"]
            ax.bar(np.array(leads) + (j - (len(vlist) - 1) / 2) * w, imp.reindex(leads), w, label=v)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(leads)
        ax.set_xlabel("lead [h]")
        ax.set_ylabel("improvement [%]  (bg − an) / bg")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    npan = 3 if xv else 2
    fig, axs = plt.subplots(1, npan, figsize=(7 * npan, 5))
    bars(axs[0], d, "rms", vars_, "Improvement vs observations")
    bars(axs[1], d, "truth_all", vars_, "Improvement vs HRRR analysis")
    if xv:
        bars(axs[2], extra, "rms", xv, "Improvement vs HRRR analysis (other variables)")
    fig.suptitle(f"LS-3DVar improvement by lead — {ncyc} cycles", fontsize=14, fontweight="bold")
    savefig(fig, out / "verification_improvement_bars.png", cfg["dpi"])

    # per-cycle series
    fig, axs = plt.subplots(len(vars_), 1, figsize=(11, 3.2 * len(vars_)), squeeze=False)
    for j, v in enumerate(vars_):
        ax = axs[j, 0]
        for L in sorted(d["lead"].unique()):
            m = d[(d["var"] == v) & (d["lead"] == L)].pivot_table(index="cycle", columns="state",
                                                                   values="rms", aggfunc="mean")
            imp = 100 * (m["bg"] - m["an"]) / m["bg"]
            ax.plot(range(len(imp)), imp.values, marker="o", label=f"lead {L}")
            ax.set_xticks(range(len(imp)))
            ax.set_xticklabels(imp.index, rotation=30, fontsize=8)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylabel(f"{v} impr. vs obs [%]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, ncol=6)
    fig.suptitle("Improvement per cycle (vs observations)", fontsize=14, fontweight="bold")
    savefig(fig, out / "verification_per_cycle.png", cfg["dpi"])


# =============================================================================
# main
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="plot_ls3dvar.yaml")
    ap.add_argument("--cycles", nargs="+", help="override cycles, e.g. 20260811T00Z")
    ap.add_argument("--only", nargs="+", choices=["increment", "forecast_impact", "spectra", "verification"])
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.cycles:
        cfg["cycles"] = args.cycles
    if args.only:
        cfg["plots"] = {k: (k in args.only) for k in
                        ("increment", "forecast_impact", "spectra", "verification")} | \
                       {"obs_overlay": cfg["plots"].get("obs_overlay", True)}
    cfg.setdefault("dpi", 150)
    stats = dict(NORM_STATS)
    for k, v in (cfg.get("norm_stats") or {}).items():
        stats[k] = tuple(v)

    exp = Path(cfg["experiment_dir"])
    out = Path(cfg["output_dir"])
    cycles = cfg.get("cycles") or sorted(p.name for p in exp.glob("*T*Z") if (p / "analysis.npz").exists())
    print(f"experiment {exp}\noutput     {out}\ncycles     {cycles}\nvariables  {cfg['variables']}")

    st = States(stats)
    tv = cfg.get("truth_vars") or []
    cfg["truth_vars"] = tv
    st.wanted = set(cfg["variables"]) | set(tv)
    want_truth = bool(tv) and cfg["plots"].get("verification", True)
    rows = []
    grid = None
    for cyc in cycles:
        cdir = exp / cyc
        if not (cdir / "analysis.npz").exists():
            print(f"skip {cyc}: no analysis.npz")
            continue
        grid = grid or Grid(st.npz(cdir / "background.npz"))
        print(f"\n=== {cyc} ===")
        for key, fn in (("increment", plot_increment), ("forecast_impact", plot_forecast_impact),
                        ("spectra", plot_spectra)):
            if cfg["plots"].get(key, True):
                fn(cfg, st, grid, cyc, cdir, cfg["reference_dir"], out)
        if want_truth:
            rows += truth_rows(cfg, st, grid, cyc, cdir, cfg["reference_dir"])
        st.clear()                                 # free decoded channels before the next cycle

    if cfg["plots"].get("verification", True):
        print("\n=== verification ===")
        extra = pd.DataFrame(rows) if rows else None
        if extra is not None:
            out.mkdir(parents=True, exist_ok=True)
            extra.to_csv(out / "truth_extra_vars.csv", index=False)
            print("  saved", out / "truth_extra_vars.csv")
        plot_verification(cfg, out, extra)
    print("\nDONE")


if __name__ == "__main__":
    main()
