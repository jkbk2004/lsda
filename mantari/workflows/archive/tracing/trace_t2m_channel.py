#!/usr/bin/env python3

from mantari.common import *

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

from mantari.fcst_emulator import (
    ForecastEmulator,
)


# =====================================================
# SETTINGS
# =====================================================

EPS = 1.0

TOP_N = 20

TOP_PLOT = 10


# =====================================================
# CONFIG
# =====================================================

def load_config():

    with open(TEST_CONFIG) as f:
        return yaml.safe_load(f)


# =====================================================
# PLOT
# =====================================================

def save_plot(
    channel,
    diff,
):

    vmax = np.max(
        np.abs(diff)
    )

    plt.figure(
        figsize=(8, 6)
    )

    plt.imshow(
        diff,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
    )

    plt.title(
        f"T2M Response Channel {channel}"
    )

    plt.colorbar()

    plt.tight_layout()

    outfile = (
        FIGURE_DIR
        / f"t2m_response_channel_{channel:03d}.png"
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

    cfg = load_config()

    print()
    print("=" * 80)
    print("TRACE T2M CHANNEL")
    print("=" * 80)

    # -------------------------------------------------
    # Forecast tensor
    # -------------------------------------------------

    forecast_file = (
        EXPERIMENTS_DIR
        / "archive"
        / "unpadded_output.npy"
    )

    if not forecast_file.exists():

        raise FileNotFoundError(
            f"Missing {forecast_file}"
        )

    forecast = np.load(
        forecast_file
    )

    print()
    print(
        "forecast shape:",
        forecast.shape,
    )

    # -------------------------------------------------
    # Save a snapshot
    # -------------------------------------------------

    snapshot_file = (
        EXPERIMENTS_DIR
        / "archive"
        / "forecast_snapshot.npy"
    )

    np.save(
        snapshot_file,
        forecast,
    )

    # -------------------------------------------------
    # Emulator
    # -------------------------------------------------

    emulator = ForecastEmulator(
        cfg["hrrr_npz"]
    )

    print()
    print(
        "Computing baseline T2M..."
    )

    ds0 = emulator.run(
        forecast
    )

    t2m0 = np.squeeze(
        ds0["T2M"].values
    )

    print(
        "t2m shape:",
        t2m0.shape,
    )

    nchan = forecast.shape[-1]

    results = []

    print()
    print(
        "channels:",
        nchan,
    )

    # -------------------------------------------------
    # Sweep forecast channels
    # -------------------------------------------------

    for channel in range(
        nchan
    ):

        pert = forecast.copy()

        pert[
            ...,
            channel,
        ] += EPS

        ds1 = emulator.run(
            pert
        )

        t2m1 = np.squeeze(
            ds1["T2M"].values
        )

        diff = (
            t2m1
            - t2m0
        )

        rms = float(

            np.sqrt(

                np.mean(
                    diff ** 2
                )
            )
        )

        max_abs = float(
            np.abs(diff).max()
        )

        mean_abs = float(
            np.mean(
                np.abs(diff)
            )
        )

        results.append(
            (
                channel,
                rms,
                max_abs,
                mean_abs,
            )
        )

        if channel % 10 == 0:

            print(

                f"{channel:03d} "

                f"RMS={rms:.6f} "

                f"MAX={max_abs:.6f}"
            )

    # -------------------------------------------------
    # Sort channels by response
    # -------------------------------------------------

    results = sorted(

        results,

        key=lambda x: x[1],

        reverse=True,
    )

    # -------------------------------------------------
    # Save ranking CSV
    # -------------------------------------------------

    ranking = pd.DataFrame(

        results,

        columns=[

            "channel",

            "t2m_rms",

            "t2m_max_abs",

            "t2m_mean_abs",
        ],
    )

    ranking_file = (
        EXPERIMENTS_DIR
        / "t2m_channel_ranking.csv"
    )

    ranking.to_csv(

        ranking_file,

        index=False,
    )

    print()

    print(
        "saved:",
        ranking_file,
    )

    # -------------------------------------------------
    # Print highest-impact channels
    # -------------------------------------------------

    print()
    print("=" * 80)
    print("TOP CHANNELS")
    print("=" * 80)

    top_channels = []

    for rank, (
        channel,
        rms,
        max_abs,
        mean_abs,
    ) in enumerate(

        results[:TOP_N],

        start=1,
    ):

        top_channels.append(
            channel
        )

        print()

        print(
            f"{rank:02d}"
        )

        print(
            "channel:",
            channel,
        )

        print(
            "T2M RMS:",
            rms,
        )

        print(
            "T2M MAX:",
            max_abs,
        )

        print(
            "T2M MEAN ABS:",
            mean_abs,
        )

    # -------------------------------------------------
    # Plot strongest channels
    # -------------------------------------------------

    print()
    print("=" * 80)
    print("GENERATING RESPONSE MAPS")
    print("=" * 80)

    for channel in top_channels[:TOP_PLOT]:

        pert = forecast.copy()

        pert[
            ...,
            channel,
        ] += EPS

        ds1 = emulator.run(
            pert
        )

        t2m1 = np.squeeze(
            ds1["T2M"].values
        )

        diff = (
            t2m1
            - t2m0
        )

        save_plot(
            channel,
            diff,
        )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


# =====================================================
# ENTRY
# =====================================================

if __name__ == "__main__":
    main()            
