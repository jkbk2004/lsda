#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(0, str(SRC_DIR))

import json
from pathlib import Path

import numpy as np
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


OUTDIR = (
    DECODER_DIR
    / "processor_weights"
)


def serialize_weight_shapes(weights):

    result = []

    for w in weights:

        result.append(
            {
                "shape": list(w.shape),
                "dtype": str(w.dtype),
            }
        )

    return result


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

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = {}

    print()
    print("=" * 80)
    print("EXTRACT PROCESSOR WEIGHTS")
    print("=" * 80)

    count = 0

    for layer in model.layers:

        if not layer.name.startswith(
            "processor_"
        ):
            continue

        weights = layer.get_weights()

        if len(weights) == 0:
            continue

        count += 1

        print(
            f"{count:4d}",
            layer.name,
            layer.__class__.__name__,
            f"weights={len(weights)}",
        )

        layer_dir = (
            OUTDIR
            / layer.name
        )

        layer_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        layer_info = {
            "class":
                layer.__class__.__name__,

            "weight_count":
                len(weights),

            "weights":
                serialize_weight_shapes(
                    weights
                ),
        }

        summary[
            layer.name
        ] = layer_info

        #
        # Save each weight tensor
        #

        for idx, arr in enumerate(
            weights
        ):

            outfile = (
                layer_dir
                / f"weight_{idx}.npy"
            )

            np.save(
                outfile,
                arr,
            )

    #
    # Summary JSON
    #

    json_file = (
        OUTDIR
        / "processor_summary.json"
    )

    with open(
        json_file,
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print()
    print("=" * 80)
    print("PROCESSOR BLOCKS")
    print("=" * 80)

    blocks = set()

    for layer in model.layers:

        if not layer.name.startswith(
            "processor_"
        ):
            continue

        parts = layer.name.split("_")

        #
        # processor_0_res_1_...
        #

        if len(parts) >= 4:

            block = "_".join(
                parts[:4]
            )

            blocks.add(block)

    for name in sorted(blocks):

        print(name)

    print()

    print(
        "block count:",
        len(blocks)
    )

    print()

    print(
        "weights saved:",
        OUTDIR
    )

    print(
        "summary saved:",
        json_file
    )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
