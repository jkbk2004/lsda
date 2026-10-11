#!/usr/bin/env python3

from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))

import tensorflow as tf

from mantari.common import *

sys.path.insert(0, "src")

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


def get_shape(layer):
    try:
        return tuple(layer.output.shape)
    except Exception:
        return None


def is_4d(shape):
    return (
        shape is not None
        and len(shape) == 4
    )


def tensor_area(shape):

    if not is_4d(shape):
        return None

    h = shape[1]
    w = shape[2]

    if h is None or w is None:
        return None

    return h * w


def dump_all_layers(model):

    print()
    print("=" * 100)
    print("ALL MODEL LAYERS")
    print("=" * 100)

    for idx, layer in enumerate(model.layers):

        shape = get_shape(layer)

        print(
            f"{idx:5d} "
            f"{layer.name:60s} "
            f"{shape}"
        )


def detect_resolution_changes(model):

    print()
    print("=" * 100)
    print("RESOLUTION CHANGES")
    print("=" * 100)

    prev_hw = None

    for idx, layer in enumerate(model.layers):

        shape = get_shape(layer)

        if not is_4d(shape):
            continue

        h = shape[1]
        w = shape[2]

        if h is None or w is None:
            continue

        hw = (h, w)

        if prev_hw is None:
            prev_hw = hw
            continue

        if hw != prev_hw:

            print()
            print(f"Layer : {idx}")
            print(f"Name  : {layer.name}")
            print(f"Shape : {shape}")
            print(f"Change: {prev_hw} -> {hw}")

            prev_hw = hw


def find_keywords(model):

    keywords = [
        "enc",
        "dec",
        "processor",
        "bottleneck",
        "latent",
        "bridge",
        "middle",
        "recomp",
        "output_refine",
        "output_conv",
        "pool",
        "up",
        "down",
    ]

    print()
    print("=" * 100)
    print("KEYWORD MATCHES")
    print("=" * 100)

    for idx, layer in enumerate(model.layers):

        lname = layer.name.lower()

        for key in keywords:

            if key in lname:

                print(
                    f"{idx:5d} "
                    f"{layer.name:60s} "
                    f"{get_shape(layer)}"
                )

                break


def find_smallest_tensors(model):

    candidates = []

    for idx, layer in enumerate(model.layers):

        shape = get_shape(layer)

        if not is_4d(shape):
            continue

        area = tensor_area(shape)

        if area is None:
            continue

        candidates.append(
            (
                area,
                idx,
                layer.name,
                shape,
            )
        )

    candidates.sort(
        key=lambda x: x[0]
    )

    print()
    print("=" * 100)
    print("SMALLEST SPATIAL TENSORS")
    print("=" * 100)

    for area, idx, name, shape in candidates[:50]:

        print(
            f"{idx:5d} "
            f"{name:60s} "
            f"{shape} "
            f"area={area}"
        )

    if len(candidates) > 0:

        area, idx, name, shape = candidates[0]

        print()
        print("=" * 100)
        print("BOTTLENECK GUESS")
        print("=" * 100)

        print(f"index : {idx}")
        print(f"layer : {name}")
        print(f"shape : {shape}")


def summarize_unet(model):

    print()
    print("=" * 100)
    print("POSSIBLE ENCODER / BOTTLENECK / DECODER")
    print("=" * 100)

    tensors = []

    for idx, layer in enumerate(model.layers):

        shape = get_shape(layer)

        if not is_4d(shape):
            continue

        h = shape[1]
        w = shape[2]
        c = shape[3]

        if (
            h is None
            or w is None
            or c is None
        ):
            continue

        tensors.append(
            (
                idx,
                layer.name,
                h,
                w,
                c,
            )
        )

    tensors.sort(
        key=lambda x: x[2] * x[3]
    )

    print()
    print("Smallest feature maps:")

    for row in tensors[:20]:

        idx, name, h, w, c = row

        print(
            f"{idx:5d} "
            f"{name:50s} "
            f"{h:4d}x{w:4d}x{c}"
        )


def main():

    print()
    print("=" * 100)
    print("LOADING MODEL")
    print("=" * 100)

    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )

    print()
    print("Model loaded successfully.")
    print()

    dump_all_layers(model)

    detect_resolution_changes(model)

    find_keywords(model)

    find_smallest_tensors(model)

    summarize_unet(model)

    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
