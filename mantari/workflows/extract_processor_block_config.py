#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

import json
from pathlib import Path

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


BLOCK_PREFIX = "processor_0_res_1"

OUTFILE = (
    DECODER_DIR
    / f"{BLOCK_PREFIX}_config.json"
)


def make_json_safe(obj):

    if isinstance(
        obj,
        (str, int, float, bool)
    ):
        return obj

    if obj is None:
        return None

    if isinstance(obj, dict):

        return {
            str(k): make_json_safe(v)
            for k, v in obj.items()
        }

    if isinstance(
        obj,
        (list, tuple)
    ):

        return [
            make_json_safe(x)
            for x in obj
        ]

    return str(obj)


def get_weight_shapes(layer):

    shapes = []

    for w in layer.weights:

        shapes.append(
            {
                "name": w.name,
                "shape": list(w.shape),
            }
        )

    return shapes


def layer_info(layer):

    rec = {
        "name": layer.name,
        "class": layer.__class__.__name__,
        "weight_shapes":
            get_weight_shapes(layer),
    }

    try:

        rec["config"] = make_json_safe(
            layer.get_config()
        )

    except Exception as e:

        rec["config_error"] = str(e)

    try:

        rec["input_shape"] = str(
            layer.input.shape
        )

    except Exception:
        pass

    try:

        rec["output_shape"] = str(
            layer.output.shape
        )

    except Exception:
        pass

    return rec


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

    block_layers = []

    print()
    print("=" * 80)
    print("DISCOVER BLOCK")
    print("=" * 80)

    for layer in model.layers:

        if layer.name.startswith(
            BLOCK_PREFIX
        ):

            block_layers.append(
                layer
            )

            print(
                layer.name,
                layer.__class__.__name__,
            )

    print()

    print(
        "layer count:",
        len(block_layers)
    )

    results = []

    for layer in block_layers:

        results.append(
            layer_info(layer)
        )

    OUTFILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTFILE,
        "w",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )

    print()

    print(
        "written:",
        OUTFILE
    )

    print()

    print("=" * 80)
    print("BLOCK SUMMARY")
    print("=" * 80)

    for r in results:

        print()

        print(
            r["name"]
        )

        print(
            "class:",
            r["class"]
        )

        for w in r[
            "weight_shapes"
        ]:

            print(
                "   ",
               w["shape"]
            )

    print()

    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
