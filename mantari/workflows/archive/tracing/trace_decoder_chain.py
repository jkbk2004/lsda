#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

import tensorflow as tf
import resnet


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


def show_outbound(layer):

    print()
    print("=" * 80)
    print(layer.name)
    print("=" * 80)

    for node in layer._outbound_nodes:

        try:

            print(
                " ->",
                node.layer.name
            )

        except Exception as e:

            print(
                node,
                e,
            )


def main():

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )

    layers_to_trace = [

        "encoder_2_maxpooling",

        "processor_13_res_14_relu",

        "decoder_0_upsampling",
        "decoder_0_concat",
        "decoder_0_recomp",

        "decoder_1_upsampling",
        "decoder_1_concat",
        "decoder_1_recomp",

        "decoder_2_upsampling",
        "decoder_2_concat",
        "decoder_2_recomp",

        "output_refine_recomp",

        "shortcut_output",

        "unpadded_output",
    ]

    for name in layers_to_trace:

        layer = model.get_layer(name)

        show_outbound(layer)


if __name__ == "__main__":
    main()
