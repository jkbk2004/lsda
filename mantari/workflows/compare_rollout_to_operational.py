#!/usr/bin/env python3

from mantari.common import *

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt


# =====================================================
# SETTINGS
# =====================================================

OPERATIONAL_DIR = (
    "/home/jonggyunkim/runs/s3/"
    "HRRRCast-live/subrun.ref/"
    "20260811/00"
)

LEADS = [
    1,
    2,
    3,
]

FIELDS = [

    "T2M",
    "D2M",

    "R2M",
    "SPFH2M",

    "PWAT",

    "CAPE",
    "CIN",
]


# =====================================================
# METRICS
# =====================================================

def compute_metrics(
    truth,
    test,
):

    diff = test - truth

    rmse = np.sqrt(
        np.mean(
            diff ** 2
        )
    )

    mae = np.mean(
        np.abs(diff)
    )

    bias = np.mean(
        diff
    )

    corr = np.corrcoef(
        truth.ravel(),
        test.ravel(),
    )[0, 1]

    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "bias": float(bias),
        "corr": float(corr),
    }


# =====================================================
# PLOT
# =====================================================

def save_plot(
    field_name,
    lead,
    truth,
    test,
):

    diff = test - truth

    vmax = np.max(
        np.abs(diff)
    )

    fig = plt.figure(
        figsize=(15, 5)
    )

    ax1 = fig.add_subplot(
        131
    )

    im = ax1.imshow(
        truth,
        origin="lower",
    )

    ax1.set_title(
        f"{field_name} Operational"
    )

    plt.colorbar(
        im,
        ax=ax1,
    )

    ax2 = fig.add_subplot(
        132
    )

    im = ax2.imshow(
        test,
        origin="lower",
    )

    ax2.set_title(
        f"{field_name} Standalone"
    )

    plt.colorbar(
        im,
        ax=ax2,
    )

    ax3 = fig.add_subplot(
        133
    )

    im = ax3.imshow(
        diff,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )

    ax3.set_title(
        "Difference"
    )

    plt.colorbar(
        im,
        ax=ax3,
    )

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        /
        f"rollout_f{lead:02d}_{field_name.lower()}.png"
    )

    plt.savefig(
        outfile,
        dpi=150,
    )

    plt.close()

    print(outfile)


# =====================================================
# MAIN
# =====================================================

def main():

    print()
    print("=" * 80)
    print("ROLLOUT VS OPERATIONAL")
    print("=" * 80)

    for lead in LEADS:

        standalone_file = (
            EXPERIMENTS_DIR
            /
            f"standalone_f{lead:02d}.nc"
        )

        operational_file = (
            f"{OPERATIONAL_DIR}/"
            f"hrrrcast_m00_f{lead:02d}.nc"
        )

        print()
        print("=" * 80)
        print(
            f"LEAD f{lead:02d}"
        )
        print("=" * 80)

        print()
        print(
            "Standalone:"
        )

        print(
            standalone_file
        )

        print()

        print(
            "Operational:"
        )

        print(
            operational_file
        )

        ds_test = xr.open_dataset(
            standalone_file
        )

        ds_truth = xr.open_dataset(
            operational_file
        )

        for field in FIELDS:

            if field not in ds_test:
                continue

            if field not in ds_truth:
                continue

            truth = np.squeeze(
                np.asarray(
                    ds_truth[field]
                )
            )

            test = np.squeeze(
                np.asarray(
                    ds_test[field]
                )
            )

            metrics = (
                compute_metrics(
                    truth,
                    test,
                )
            )

            print()
            print(field)

            print(
                "RMSE:",
                metrics["rmse"]
            )

            print(
                "MAE:",
                metrics["mae"]
            )

            print(
                "Bias:",
                metrics["bias"]
            )

            print(
                "Corr:",
                metrics["corr"]
            )

            save_plot(
                field,
                lead,
                truth,
                test,
            )

        ds_test.close()
        ds_truth.close()

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


# =====================================================
# ENTRY
# =====================================================

if __name__ == "__main__":
    main()
