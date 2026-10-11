#!/usr/bin/env python3

from mantari.common import *

import numpy as np
import tensorflow as tf
import yaml

from pathlib import Path
import sys

SRC_DIR = (
    Path(__file__)
    .resolve()
    .parents[2]
    / "src"
)

sys.path.insert(
    0,
    str(SRC_DIR)
)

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
# CONFIG
# =====================================================

def load_config():

    with open(TEST_CONFIG) as f:
        return yaml.safe_load(f)


# =====================================================
# HELPERS
# =====================================================

def describe(name, arr):

    print()
    print(name)

    print(
        "shape:",
        arr.shape
    )

    print(
        "mean:",
        float(arr.mean())
    )

    print(
        "std:",
        float(arr.std())
    )

    print(
        "min:",
        float(arr.min())
    )

    print(
        "max:",
        float(arr.max())
    )


def compare(reference, test):

    if reference.shape != test.shape:

        return None

    rmse = np.sqrt(
        np.mean(
            (reference - test) ** 2
        )
    )

    corr = np.corrcoef(
        reference.ravel(),
        test.ravel()
    )[0, 1]

    return rmse, corr


# =====================================================
# MAIN
# =====================================================

def main():

    cfg = load_config()

    print()
    print("=" * 80)
    print("EXTRACT BOTTLENECK")
    print("=" * 80)

    # -------------------------------------------------
    # Input
    # -------------------------------------------------

    npz = np.load(
        cfg["hrrr_npz"],
        allow_pickle=True,
    )

    model_input = npz[
        "model_input"
    ].astype(np.float32)

    describe(
        "model_input",
        model_input
    )

    # -------------------------------------------------
    # Reference latent
    # -------------------------------------------------

    latent_reference = np.load(
        EXPERIMENTS_DIR
        / "latent"
        / "latent_background.npy"
    )

    describe(
        "latent_reference",
        latent_reference
    )

    # -------------------------------------------------
    # Model
    # -------------------------------------------------

    print()
    print("Loading model...")

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    print(
        "SUCCESS"
    )

    # -------------------------------------------------
    # Candidate bottlenecks
    # -------------------------------------------------

    candidate_names = []

    print()
    print("=" * 80)
    print("CANDIDATE LAYERS")
    print("=" * 80)

    for layer in model.layers:

        name = layer.name.lower()

        if (

            "processor" in name

            or

            "encoder" in name

            or

            "maxpool" in name

            or

            "bottleneck" in name

        ):

            print(
                layer.name
            )

            candidate_names.append(
                layer.name
            )

    outputs = []

    found_names = []

    for layer_name in candidate_names:

        try:

            layer = model.get_layer(
                layer_name
            )

            outputs.append(
                layer.output
            )

            found_names.append(
                layer_name
            )

        except Exception:

            pass

    probe = tf.keras.Model(

        inputs=model.input,

        outputs=outputs,
    )

    tensors = probe(

        model_input,

        training=False,
    )

    print()
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)

    for name, tensor in zip(
        found_names,
        tensors,
    ):

        arr = tensor.numpy()

        describe(
            name,
            arr
        )

        #
        # compare if shape matches
        #

        if (
            arr.shape
            ==
            latent_reference.shape
        ):

            metrics = compare(
                latent_reference,
                arr
            )

            if metrics is not None:

                rmse, corr = metrics

                print()

                print(
                    "RMSE:",
                    float(rmse)
                )

                print(
                    "CORR:",
                    float(corr)
                )

        #
        # save candidate
        #

        outfile = (
            EXPERIMENTS_DIR
            / "archive"
            / f"{name}.npy"
        )

        outfile.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        np.save(
            outfile,
            arr,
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
