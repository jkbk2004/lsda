#!/bin/bash
# =============================================================================
# cycle_ls3dvar.sh — hourly LS-3DVar cycling + forecast-impact verification
#
# For each cycle H in [START, END]:
#   background  first cycle : HRRRCast F01 from the reference HRRR analysis at H-1 (cold start)
#               later cycles : F01 from the LS-3DVar analysis at H-1        (cycled)
#   analysis    LS-3DVar (baseline config) with obsdb/<type>/<H>, truth = HRRR analysis at H
#   forecasts   F01..F03 from the analysis  (an)  and from the background (bg, no-DA control)
#   verify      lead 0 at H, lead L at H+L: vs obsdb and vs reference HRRR analysis
#               -> $EXP/verification.csv  (one row per cycle/lead/state/var)
#
# usage:
#   ./cycle_ls3dvar.sh 2026-08-11T00 2026-08-11T03
#   RESUME=1 ./cycle_ls3dvar.sh ...        # skip steps whose outputs exist
# =============================================================================
set -euo pipefail

START=${1:?usage: cycle_ls3dvar.sh START END   e.g. 2026-08-11T00 2026-08-11T03}
END=${2:?usage: cycle_ls3dvar.sh START END}

# ---- settings (override by env) --------------------------------------------
REPO=${REPO:-/home/jonggyunkim/runs/s3/wxbox_cylc/external/HRRRCast-live}
DATA=${DATA:-/home/jonggyunkim/runs/s3/HRRRCast-live}
REF=${REF:-$DATA/reference/hrrr_ana}
OBS=${OBS:-$DATA/obsdb}
OBS_TYPES=${OBS_TYPES:-"asos tempest grenade"}
EXP=${EXP:-$DATA/experiments/ls3dvar_cycling}
BASE_CFG=${BASE_CFG:-$REPO/mantari/config/test.yaml}
LEADS=${LEADS:-"1 2 3"}
HOLDOUT=${HOLDOUT:-0.0}            # cycling: assimilate everything; forecasts verify independently
RESUME=${RESUME:-0}
CONDA_ENV=${CONDA_ENV:-hrrrcast}
LS3DVAR_ARGS=${LS3DVAR_ARGS:-"--control pca --corr-length 1 --sigma-b 10 \
  --block T2M:0.8:20:land --block D2M:1.2:20:land --block PRES:40:10"}

# shellcheck disable=SC1091
source ~/miniforge3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"
cd "$REPO"
mkdir -p "$EXP"
CSV="$EXP/verification.csv"

cycstr() { date -u -d "@$1" +%Y%m%dT%HZ; }
ymd_hh() { date -u -d "@$1" +%Y%m%d_%H; }
have()   { [[ "$RESUME" == "1" && -s "$1" ]]; }

echo "LS-3DVar cycling $START .. $END   leads: $LEADS   holdout: $HOLDOUT"
echo "  repo $REPO"
echo "  ref  $REF"
echo "  obs  $OBS"
echo "  exp  $EXP"
echo "  args $LS3DVAR_ARGS"

t=$(date -u -d "${START/T/ }:00" +%s)
t_end=$(date -u -d "${END/T/ }:00" +%s)
first=1

while (( t <= t_end )); do
    cyc=$(cycstr "$t");          tag=$(ymd_hh "$t")
    prev=$(cycstr $(( t - 3600 ))); ptag=$(ymd_hh $(( t - 3600 )))
    dir="$EXP/$cyc"; mkdir -p "$dir"
    ref_hrrr="$REF/$cyc/hrrr_${tag}.npz"; ref_gfs="$REF/$cyc/gfs_${tag}.npz"

    echo; echo "================================ $cyc ================================"
    [[ -f "$ref_hrrr" && -f "$ref_gfs" ]] || { echo "missing reference $REF/$cyc"; exit 1; }

    # ---- background -------------------------------------------------------
    bg="$dir/background.npz"
    if ! have "$bg"; then
        if (( first )) || [[ ! -s "$EXP/$prev/fcst_an_f01.npz" ]]; then
            echo "[bg] cold start: F01 from reference HRRR analysis $prev"
            python -m mantari.workflows.make_forecast_background \
                --hrrr-npz "$REF/$prev/hrrr_${ptag}.npz" --gfs-npz "$REF/$prev/gfs_${ptag}.npz" \
                --lead 1 --out "$bg" > "$dir/background.log" 2>&1
        else
            echo "[bg] cycled: F01 from analysis $prev"
            cp "$EXP/$prev/fcst_an_f01.npz" "$bg"
        fi
    fi

    # ---- per-cycle config -------------------------------------------------
    python - "$BASE_CFG" "$dir/config.yaml" "$bg" "$ref_gfs" "$OBS" "$cyc" "$dir/ls3dvar" $OBS_TYPES <<'EOF'
import sys, yaml
base, out, bg, gfs, obs, cyc, odir, *types = sys.argv[1:]
c = yaml.safe_load(open(base))
c["hrrr_npz"], c["gfs_npz"] = bg, gfs
c.setdefault("observations", {})["providers"] = [
    {"type": t, "path": f"{obs}/{t}/{cyc}"} for t in types]
c.setdefault("outputs", {})["directory"] = odir
yaml.safe_dump(c, open(out, "w"), sort_keys=False)
EOF

    # ---- analysis ---------------------------------------------------------
    an="$dir/analysis.npz"
    if ! have "$an"; then
        echo "[an] LS-3DVar"
        # shellcheck disable=SC2086
        python -m mantari.workflows.test_ls3dvar_analysis_t2m_d2m_ps --config "$dir/config.yaml" \
            $LS3DVAR_ARGS --holdout "$HOLDOUT" --truth-npz "$ref_hrrr" --analysis-out "$an" \
            > "$dir/analysis.log" 2>&1 || { echo "analysis failed: $dir/analysis.log"; exit 1; }
        grep -A12 "O-B -> O-A rms" "$dir/analysis.log" | grep -E "assimilated|mean\(H|T2M |D2M |PRES " || true
    fi

    # ---- forecasts from analysis and background ---------------------------
    for src in an bg; do
        init=$([[ $src == an ]] && echo "$an" || echo "$bg")
        last="$dir/fcst_${src}_f$(printf %02d "${LEADS##* }").npz"
        if ! have "$last"; then
            echo "[fc] F0{${LEADS// /,}} from $src"
            # shellcheck disable=SC2086
            python -m mantari.workflows.make_forecast_background --hrrr-npz "$init" --gfs-npz "$ref_gfs" \
                --lead $LEADS --out "$dir/fcst_${src}_f{lead:02d}.npz" > "$dir/fcst_${src}.log" 2>&1 \
                || { echo "forecast failed: $dir/fcst_${src}.log"; exit 1; }
        fi
    done

    # ---- verification -----------------------------------------------------
    python -m mantari.workflows.verify_state --state an="$an" bg="$bg" --obs-root "$OBS" \
        --obs-types $OBS_TYPES --truth-npz "$ref_hrrr" --csv "$CSV" --meta cycle="$cyc" lead=0 \
        2>>"$dir/verify.log" | sed -n '/^VERIFICATION/,$p'
    for L in $LEADS; do
        tv=$(( t + L * 3600 )); vcyc=$(cycstr "$tv"); vtag=$(ymd_hh "$tv")
        truth="$REF/$vcyc/hrrr_${vtag}.npz"
        targs=(); [[ -f "$truth" ]] && targs=(--truth-npz "$truth")
        python -m mantari.workflows.verify_state \
            --state an="$dir/fcst_an_f$(printf %02d "$L").npz" bg="$dir/fcst_bg_f$(printf %02d "$L").npz" \
            --obs-root "$OBS" --obs-types $OBS_TYPES "${targs[@]}" --csv "$CSV" \
            --meta cycle="$cyc" lead="$L" 2>>"$dir/verify.log" | sed -n '/^VERIFICATION/,$p'
    done

    first=0
    t=$(( t + 3600 ))
done

# ---- summary over cycles ----------------------------------------------------
python - "$CSV" <<'EOF'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1])
d["lead"] = d["lead"].astype(int)
d = d.drop_duplicates(["cycle", "lead", "state", "var"], keep="last")
print("\n" + "=" * 90 + "\nSUMMARY (mean over cycles)   O-F rms vs obs   |   rms vs HRRR analysis (all)\n" + "=" * 90)
for var in ("T2M", "D2M", "PS"):
    s = d[d["var"] == var].pivot_table(index="lead", columns="state", values=["rms", "truth_all"], aggfunc="mean")
    if s.empty:
        continue
    print(f"\n{var}")
    print(f"{'lead':>4s} {'obs bg':>9s} {'obs an':>9s} {'impr%':>7s}   {'ref bg':>9s} {'ref an':>9s} {'impr%':>7s}")
    for L, r in s.iterrows():
        ob, oa = r[("rms", "bg")], r[("rms", "an")]
        tb, ta = r[("truth_all", "bg")], r[("truth_all", "an")]
        print(f"{L:4d} {ob:9.3f} {oa:9.3f} {100 * (ob - oa) / ob:+7.2f}   {tb:9.3f} {ta:9.3f} {100 * (tb - ta) / tb:+7.2f}")
print(f"\n(cycles: {d['cycle'].nunique()}; csv: {sys.argv[1]})")
EOF
