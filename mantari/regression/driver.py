#!/usr/bin/env python3

from pathlib import Path
import subprocess
import sys


# =====================================================
# TEST LIST
# =====================================================

HERE = Path(__file__).resolve().parent

TESTS = [

    HERE / "test_analysis.py",

    HERE / "test_t2m_operator.py",

    HERE / "test_fcst_emulator.py",

    HERE / "test_forecast_reproduction.py",

    HERE / "test_control_vector.py",

    HERE / "test_analysis_npz.py",

    HERE / "test_forecast_cycle.py",

    HERE / "test_lsda.py",

    HERE / "test_cost_function.py",

    HERE / "test_observation_cost.py",

    HERE / "test_cost_function.py",

    HERE / "test_observation_operator.py",

    HERE / "test_optimizer.py",

    HERE / "test_observation_provider.py",

    HERE / "test_state.py",

    HERE / "test_forecast_mapper.py",

    HERE / "test_lbfgs_optimizer.py",

    HERE / "test_lbfgs_lsda.py",
    
]


# =====================================================
# RUN TEST
# =====================================================

def run_test(test_file):

    print()
    print("=" * 60)
    print(test_file.name)
    print("=" * 60)

    result = subprocess.run(
        [
            sys.executable,
            str(test_file),
        ]
    )

    return result.returncode


# =====================================================
# MAIN
# =====================================================

def main():

    failures = []

    print()
    print("=" * 80)
    print("MANTARI REGRESSION SUITE")
    print("=" * 80)

    for test in TESTS:

        if not test.exists():

            failures.append(
                test.name
            )

            print()
            print(
                f"MISSING: {test}"
            )

            continue

        rc = run_test(
            test
        )

        if rc != 0:

            failures.append(
                test.name
            )

    print()
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    if failures:

        print()

        print(
            "FAILED TESTS:"
        )

        for name in failures:

            print(
                "  -",
                name,
            )

        print()

        print(
            f"{len(failures)} test(s) failed."
        )

        sys.exit(1)

    else:

        print()

        print(
            f"PASS: {len(TESTS)} test(s)"
        )

        print(
            "ALL TESTS PASSED"
        )

        sys.exit(0)


# =====================================================
# ENTRY
# =====================================================

if __name__ == "__main__":
    main()
