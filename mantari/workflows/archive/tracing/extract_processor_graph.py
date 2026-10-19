#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

import json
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


OUTFILE = (
    DECODER_DIR
    / "processor_graph.json"
)


def tensor_name(obj):

    try:
        return obj.name
    except Exception:
        return str(obj)


def serialize_layer(layer):

    record = {
        "name": layer.name,
        "class": layer.__class__.__name__,
        "inputs": [],
        "output": None,
        "config": {},
    }

    #
    # inputs
    #

    try:

        inputs = layer.input

        if not isinstance(
            inputs,
            (list, tuple),
        ):
            inputs = [inputs]

        for t in inputs:

            record["inputs"].append(
                tensor_name(t)
            )

    except Exception:
        pass

    #
    # output
    #

    try:

        record["output"] = tensor_name(
            layer.output
        )

    except Exception:
        pass

    #
    # config
    #

    try:

        cfg = layer.get_config()

        keep = {}

        for k in [
            "filters",
            "kernel_size",
            "strides",
            "padding",
            "activation",
            "units",
            "axis",
            "pool_size",
        ]:

            if k in cfg:
                keep[k] = cfg[k]

        record["config"] = keep

    except Exception:
        pass

    return record


def main():

    print()
    print("=" * 80)
    print("LOAD MODEL")
    print("=" * 80)

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )

    graph = []

    print()
    print("=" * 80)
    print("PROCESSOR LAYERS")
    print("=" * 80)

    count = 0

    for layer in model.layers:

        if layer.name.startswith(
            "processor_"
        ):

            graph.append(
                serialize_layer(
                    layer
                )
            )

            count += 1

            print(
                f"{count:4d}",
                layer.name,
                layer.__class__.__name__,
            )

    print()

    print(
        "processor layers:",
        count
    )

    with open(
        OUTFILE,
        "w",
    ) as f:

        json.dump(
            graph,
            f,
            indent=2,
        )

    print()

    print(
        "written:",
        OUTFILE
    )

    #
    # processor entry
    #

    print()
    print("=" * 80)
    print("ENTRY")
    print("=" * 80)

    entry = model.get_layer(
        "processor_0_res_1_1_conv"
    )

    print(
        entry.input.name
    )

    print(
        entry.input.shape
    )

    #
    # processor exit
    #

    print()
    print("=" * 80)
    print("EXIT")
    print("=" * 80)

    exit_layer = model.get_layer(
        "processor_13_res_14_relu"
    )

    print(
        exit_layer.output.name
    )

    print(
        exit_layer.output.shape
    )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
