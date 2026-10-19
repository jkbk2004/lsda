from pathlib import Path
import sys

HRRRCAST_SRC = (
    Path(__file__).resolve().parents[1]
    / "src"
)

if str(HRRRCAST_SRC) not in sys.path:
    sys.path.insert(
        0,
        str(HRRRCAST_SRC),
    )
