#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime
import shutil


ROOT = Path(
    "/home/jonggyunkim/runs/s3/wxbox_cylc/external/HRRRCast-live/experiments"
)

STAMP = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

ARCHIVE = (
    ROOT
    / f"archive_redundant_{STAMP}"
)

ARCHIVE.mkdir(
    parents=True,
    exist_ok=True,
)


#
# Files that can be regenerated
#

FILES = [

    "analysis_test.npz",

    "standalone_forecast.nc",

    "standalone_f01.nc",

    "standalone_f02.nc",

    "standalone_f03.nc",
]


def move_item(path):

    if not path.exists():

        print(
            "[SKIP]",
            path.name,
        )

        return

    target = (
        ARCHIVE
        / path.name
    )

    print(
        "[MOVE]",
        path.name,
    )

    shutil.move(
        str(path),
        str(target),
    )


def main():

    print()
    print("=" * 80)
    print("ARCHIVE REDUNDANT FILES")
    print("=" * 80)

    print()

    print(
        "Archive location:"
    )

    print(
        ARCHIVE
    )

    print()

    for fname in FILES:

        move_item(
            ROOT / fname
        )

    print()

    print("=" * 80)
    print("KEEPING")
    print("=" * 80)

    keep = [

        "analysis/",

        "lsda/",

        "decoder_state/",

        "reference_inputs/",

        "latent/",

        "latent_modes/",

        "figures/",

        "20260811/",

        "standalone_exact.nc",

        "decoder_channel_ranking.csv",

        "t2m_channel_ranking.csv",
    ]

    for x in keep:

        print(
            "[KEEP]",
            x
        )

    print()

    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print()

    print(
        "No files were deleted."
    )

    print(
        "All archived files can be restored."
    )


if __name__ == "__main__":
    main()
