import sys

from mantari.common import *

sys.path.insert(
    0,
    str(SRC_DIR),
)

from diagnostics import (
    compute_diagnostics,
)

# simple re-export

__all__ = [
    "compute_diagnostics",
]
