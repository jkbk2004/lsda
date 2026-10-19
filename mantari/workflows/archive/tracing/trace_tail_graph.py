#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(
    0,
    str(SRC_DIR),
)

import tensorflow as tf
import resnet


# =====================================================
# CUSTOM OBJECTS
# =====================================================

CUSTOM_OBJECTS = {
    "CastLayer": resnet.CastLayer,
    "ChannelPoolAvg": resnet.ChannelPoolAvg,
    "ChannelSliceLayer": resnet.ChannelSliceLayer,
    "OutputMaskLayer": resnet.OutputMaskLayer,
    "RecomputeSubModel": resnet.RecomputeSubModel,
    "ReflectPadLayer": resnet.ReflectPadLayer,
    "SpatialGroupedLayer": resnet.SpatialGroupedLayer,
    "TimeCondLayer": resnet.TimeCondLayer,
    "UnpadLayer": resnet.UnpadLayer,
}


# =====================================================
# TARGET GRAPH
# =====================================================

TARGETS = [

    "output_refine_recomp",

    "diff_inputs",

    "output_cast",

    "diff_inputs_scaled",

    "shortcut_output",

    "unpadded_output",
]


# =====================================================
# HELPERS
# =====================================================

def print_tensor(
    obj,
    prefix="",
):

    try:

        print(
            prefix,
            obj.shape,
            obj.dtype,
        )

    except Exception:

        print(
            prefix,
            obj,
        )


def print_layer_info(
    layer,
):

    print()
    print("=" * 80)

    print(
        layer.name
    )

    print("=" * 80)

    print()

    print("TYPE")

    print(
        layer.__class__.__name__
    )

    print()

    print("INPUT")

    inp = layer.input

    if isinstance(
        inp,
        (list, tuple),
    ):

        for i, item in enumerate(inp):

            print_tensor(
                item,
                f"[{i}]"
            )

    else:

        print_tensor(inp)

    print()

    print("OUTPUT")

    out = layer.output

    if isinstance(
        out,
        (list, tuple),
    ):

        for i, item in enumerate(out):

            print_tensor(
                item,
                f"[{i}]"
            )

    else:

        print_tensor(out)


# =====================================================
# MAIN
# =====================================================

def main():

    print()
    print("=" * 80)
    print("TRACE TAIL GRAPH")
    print("=" * 80)

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    print()

    print(
        "model loaded"
    )

    print()

    print(
        "tail layers:"
    )

    for name in TARGETS:

        try:

            layer = (
                model.get_layer(
                    name
                )
            )

            print(
                "FOUND:",
                name
            )

        except Exception:

            print(
                "MISSING:",
                name
            )

    print()
    print("=" * 80)
    print("DETAILS")
    print("=" * 80)

    for name in TARGETS:

        try:

            layer = model.get_layer(
                name
            )

            print_layer_info(
                layer
            )

        except Exception:

            pass

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


# =====================================================
# ENTRY
# =====================================================

if __name__ == "__main__":
    main()
