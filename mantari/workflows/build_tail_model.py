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
# SETTINGS
# =====================================================

ROOT_NODE = "output_refine_recomp"

TARGET_NODE = "unpadded_output"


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
# GRAPH WALKER
# =====================================================

def consumers(model, tensor_name):

    found = []

    for layer in model.layers:

        try:

            inp = layer.input

            if not isinstance(
                inp,
                (list, tuple),
            ):
                inp = [inp]

            for t in inp:

                try:

                    if (
                        t.name
                        ==
                        tensor_name
                    ):

                        found.append(
                            layer
                        )

                except Exception:

                    pass

        except Exception:

            pass

    return found


def recursive_forward(
    model,
    layer_name,
    visited=None,
    depth=0,
):

    if visited is None:

        visited = set()

    if layer_name in visited:

        return

    visited.add(
        layer_name
    )

    layer = model.get_layer(
        layer_name
    )

    print(
        "  " * depth
        +
        f"{layer.name}"
    )

    try:

        tensor_name = (
            layer.output.name
        )

    except Exception:

        return

    for child in consumers(

        model,

        tensor_name,
    ):

        recursive_forward(

            model,

            child.name,

            visited,

            depth + 1,
        )


# =====================================================
# LAYER DUMP
# =====================================================

def dump_layer(
    layer
):

    print()
    print("=" * 80)

    print(
        layer.name
    )

    print("=" * 80)

    print()

    print(
        "TYPE:"
    )

    print(
        layer.__class__.__name__
    )

    print()

    print(
        "INPUTS:"
    )

    inp = layer.input

    if not isinstance(
        inp,
        (list, tuple),
    ):

        inp = [inp]

    for t in inp:

        try:

            print(
                t.name,
                t.shape,
            )

        except Exception:

            pass

    print()

    print(
        "OUTPUT:"
    )

    try:

        print(
            layer.output.name,
            layer.output.shape,
        )

    except Exception:

        pass


# =====================================================
# MAIN
# =====================================================

def main():

    print()
    print("=" * 80)
    print("BUILD TAIL MODEL")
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
        "ROOT:"
    )

    print(
        ROOT_NODE
    )

    print()

    print(
        "TARGET:"
    )

    print(
        TARGET_NODE
    )

    print()

    print("=" * 80)
    print("DEPENDENCY GRAPH")
    print("=" * 80)

    recursive_forward(
        model,
        ROOT_NODE,
    )

    print()
    print("=" * 80)
    print("ROOT DETAILS")
    print("=" * 80)

    dump_layer(
        model.get_layer(
            ROOT_NODE
        )
    )

    print()
    print("=" * 80)
    print("TARGET DETAILS")
    print("=" * 80)

    dump_layer(
        model.get_layer(
            TARGET_NODE
        )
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
