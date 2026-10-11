#!/usr/bin/env python3

from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).parent


TESTS = [

    #
    # Latent -> runtime extraction
    #

    (
        "Latent Extraction",
        "mantari.workflows.test_latent_extraction",
    ),

    #
    # Validated decoder path
    #

    (
        "Decoder Features",
        "mantari.workflows.test_decoder_features",
    ),

    #
    # Forecast reconstruction
    #

    (
        "Forecast Mapping",
        "mantari.workflows.test_forecast_mapping",
    ),

    #
    # Processor → forecast response
    #

    (
        "Processor Response",
        "mantari.workflows.test_processor_response",
    ),
]

def banner(title):

    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def run_test(name, module):

    banner(name)

    t0 = time.time()

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            module,
        ]
    )

    elapsed = (
        time.time()
        - t0
    )

    status = (
        result.returncode == 0
    )

    print()

    print(
        "STATUS :",
        "PASS" if status else "FAIL",
    )

    print(
        "SECONDS:",
        f"{elapsed:.1f}",
    )

    return status


def main():

    banner(
        "MANTARI REGRESSION SUITE V2"
    )

    passed = 0
    failed = 0

    failures = []

    for name, module in TESTS:

        ok = run_test(
            name,
            module,
        )

        if ok:

            passed += 1

        else:

            failed += 1

            failures.append(
                module
            )

    banner(
        "SUMMARY"
    )

    print(
        "PASSED:",
        passed,
    )

    print(
        "FAILED:",
        failed,
    )

    if failures:

        print()

        print(
            "FAILED TESTS"
        )

        for f in failures:

            print(
                "  -",
                f,
            )

    print()

    if failed == 0:

        print(
            "ALL REGRESSION TESTS PASSED"
        )

        sys.exit(0)

    print(
        "REGRESSION FAILURE DETECTED"
    )

    sys.exit(1)


if __name__ == "__main__":
    main()
