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

model = tf.keras.models.load_model(
    str(MODEL_PATH),
    custom_objects=CUSTOM_OBJECTS,
    compile=False,
    safe_mode=False,
)

for name in [
    "decoder_0_recomp",
    "decoder_1_recomp",
    "decoder_2_recomp",
    "output_refine_recomp",
    "output_cast",
    "shortcut_output",
    "unpadded_output",
]:
    layer = model.get_layer(name)

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    print("CLASS:", layer.__class__.__name__)

    cfg = layer.get_config()

    print("CONFIG KEYS:")
    print(cfg.keys())
