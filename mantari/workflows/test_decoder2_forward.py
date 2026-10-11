#!/usr/bin/env python3

from mantari.common import *

import sys
sys.path.insert(
    0,
    str(SRC_DIR),
)

import numpy as np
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
# MAIN
# =====================================================

def main():

    print()
    print("=" * 80)
    print("TEST DECODER2 FORWARD")
    print("=" * 80)

    #
    # Load archived tensors
    #

    decoder2 = np.load(
        EXPERIMENTS_DIR
        / "archive"
        / "decoder_2_recomp.npy"
    )

    time_embedding = np.load(
        EXPERIMENTS_DIR
        / "archive"
        / "time_embedding.npy"
    )

    output_refine_ref = np.load(
        EXPERIMENTS_DIR
        / "archive"
        / "output_refine_recomp.npy"
    )

    print()

    print(
        "decoder2:",
        decoder2.shape
    )

    print(
        "time:",
        time_embedding.shape
    )

    print(
        "reference:",
        output_refine_ref.shape
    )

    #
    # Load operational model
    #

    model = tf.keras.models.load_model(

        str(MODEL_PATH),

        custom_objects=
            CUSTOM_OBJECTS,

        compile=False,

        safe_mode=False,
    )

    #
    # Locate layer
    #

    layer = model.get_layer(
        "output_refine_recomp"
    )

    print()
    print(
        "layer type:",
        layer.__class__.__name__
    )

    #
    # Build tiny submodel
    #

    submodel = tf.keras.Model(

        inputs=layer.input,

        outputs=layer.output,
    )

    print()

    print(
        "submodel built"
    )

    #
    # Evaluate
    #

    prediction = submodel(

        [
            decoder2,
            time_embedding,
        ],

        training=False,
    )

    prediction = prediction.numpy()

    print()

    print(
        "prediction:",
        prediction.shape
    )

    #
    # Compare
    #

    diff = (
        prediction
        - output_refine_ref
    )

    rmse = np.sqrt(
        np.mean(
            diff ** 2
        )
    )

    corr = np.corrcoef(

        prediction.ravel(),

        output_refine_ref.ravel(),

    )[0, 1]

    print()

    print(
        "RMSE:",
        float(rmse)
    )

    print(
        "CORR:",
        float(corr)
    )

    print()

    if corr > 0.999:

        print(
            "SUCCESS"
        )

        print(
            "output_refine_recomp can be reproduced independently."
        )

    else:

        print(
            "FAIL"
        )

        print(
            "submodel reproduction not exact."
        )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
