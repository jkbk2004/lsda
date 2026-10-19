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


TARGETS = [

    "diff_inputs",

    "diff_inputs_scaled",

    "shortcut_output",

    "unpadded_output",
]


# =====================================================
# HELPER
# =====================================================

def describe_tensor(
    tensor,
):

    try:

        print(
            "name:",
            tensor.name,
        )

    except Exception:

        pass

    try:

        print(
            "shape:",
            tensor.shape,
        )

    except Exception:

        pass

    try:

        print(
            "dtype:",
            tensor.dtype,
        )

    except Exception:

        pass


# =====================================================
# MAIN
# =====================================================

def main():

    print()
    print("=" * 80)
    print("TRACE TAIL INPUTS")
    print("=" * 80)

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    for name in TARGETS:

        print()
        print("=" * 80)
        print(name)
        print("=" * 80)

        layer = model.get_layer(
            name
        )

        print()

        print(
            "TYPE:",
            layer.__class__.__name__
        )

        print()

        inputs = layer.input

        if not isinstance(
            inputs,
            (list, tuple)
        ):

            inputs = [inputs]

        print(
            "N INPUTS:",
            len(inputs)
        )

        print()

        for i, tensor in enumerate(inputs):

            print(
                f"INPUT {i}"
            )

            describe_tensor(
                tensor
            )

            print()

        print(
            "OUTPUT"
        )

        describe_tensor(
            layer.output
        )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()

