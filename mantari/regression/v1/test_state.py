#!/usr/bin/env python3

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT),
)

from mantari.state import (
    State,
)


def run():

    state = State.load_background()

    assert state.ndim == 4

    state.summary()

    print(
        "PASS state"
    )


if __name__ == "__main__":
    run()
