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
# HELPER
# =====================================================

def describe_tensor(
    tensor,
):

    try:

        print(
            "name :",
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
    print("TRACE OUTPUT MASK")
    print("=" * 80)

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    layer = model.get_layer(
        "output_mask"
    )

    print()
    print(
        "LAYER TYPE:"
    )

    print(
        layer.__class__.__name__
    )

    print()
    print("=" * 80)
    print("INPUTS")
    print("=" * 80)

    inputs = layer.input

    if not isinstance(
        inputs,
        (list, tuple),
    ):
        inputs = [inputs]

    for i, tensor in enumerate(
        inputs
    ):

        print()

        print(
            f"INPUT {i}"
        )

        describe_tensor(
            tensor
        )

    print()
    print("=" * 80)
    print("OUTPUT")
    print("=" * 80)

    describe_tensor(
        layer.output
    )

    print()
    print("=" * 80)
    print("INBOUND NODES")
    print("=" * 80)

    try:

        for n, node in enumerate(
            layer._inbound_nodes
        ):

            print()

            print(
                f"NODE {n}"
            )

            try:

                parents = (
                    node.input_tensors
                )

                if not isinstance(
                    parents,
                    (list, tuple),
                ):
                    parents = [parents]

                for p in parents:

                    print(
                        "parent:",
                        p.name
                    )

            except Exception:

                pass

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
