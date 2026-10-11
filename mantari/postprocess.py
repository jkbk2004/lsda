import sys

from mantari.common import *

# -----------------------------------------------------
# Make HRRRCast source modules importable
# -----------------------------------------------------

sys.path.insert(
    0,
    str(SRC_DIR),
)

from transform import (
    inverse_log_transform_array,
    inverse_neg_log_transform_array,
)

# =====================================================
# VARIABLES WITH SPECIAL TRANSFORMS
# =====================================================

LOG_TRANSFORM_VARS = [

    "VIS",
    "APCP",
    "HGTCC",
    "CAPE",
]

NEG_LOG_TRANSFORM_VARS = [

    "CIN",
]

# =====================================================
# APPLY INVERSE TRANSFORMS
# =====================================================

def apply_inverse_transforms(
    ds,
):
    """
    Replicate the operational HRRRCast
    postprocessing logic.

    VIS
    APCP
    HGTCC
    CAPE

        use inverse_log_transform_array()

    CIN

        uses inverse_neg_log_transform_array()
    """

    #
    # Standard log transform variables
    #

    for var in LOG_TRANSFORM_VARS:

        if var in ds:

            ds[var] = (
                inverse_log_transform_array(
                    ds[var]
                )
            )

    #
    # Signed log variables
    #

    for var in NEG_LOG_TRANSFORM_VARS:

        if var in ds:

            ds[var] = (
                inverse_neg_log_transform_array(
                    ds[var]
                )
            )

    return ds


# =====================================================
# REPORT
# =====================================================

def print_postprocess_summary():

    print()
    print("=" * 60)
    print("POSTPROCESS PIPELINE")
    print("=" * 60)

    print()
    print(
        "LOG VARIABLES:"
    )

    for name in LOG_TRANSFORM_VARS:

        print(
            " ",
            name,
        )

    print()

    print(
        "SIGNED LOG VARIABLES:"
    )

    for name in NEG_LOG_TRANSFORM_VARS:

        print(
            " ",
            name,
        )

    print()
