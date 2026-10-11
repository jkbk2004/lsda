#!/usr/bin/env python3

from pathlib import Path
import subprocess
import sys


def main():

    root = (
        Path(__file__)
        .resolve()
        .parents[1]
    )

    driver = (
        root
        / "regression"
        / "driver.py"
    )

    print()
    print("=" * 80)
    print("MANTARI REGRESSION DRIVER")
    print("=" * 80)

    print()
    print(
        "Driver:"
    )

    print(driver)

    print()

    result = subprocess.run(
        [
            sys.executable,
            str(driver),
        ]
    )

    print()

    if result.returncode == 0:

        print("=" * 80)
        print("REGRESSION SUITE PASSED")
        print("=" * 80)

    else:

        print("=" * 80)
        print("REGRESSION SUITE FAILED")
        print("=" * 80)

    sys.exit(
        result.returncode
    )


if __name__ == "__main__":
    main()

