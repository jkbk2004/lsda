#!/usr/bin/env python3

import yaml
import numpy as np
import tensorflow as tf

from keras.models import load_model

from mantari.common import TEST_CONFIG
from mantari.diffusion_runtime_tf import DiffusionRuntimeTF


with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

model = load_model(
    cfg["forecast_engine"]["model_path"],
    compile=False,
)

runtime = DiffusionRuntimeTF(
    predicted_channels=138,
    gfs_channels=42,
)

X = np.load(
    "input_debug/tf_input_f01.npy"
)

X = tf.convert_to_tensor(
    X,
    dtype=tf.float32,
)

anchor = tf.random.stateless_normal(
    [1,267,247,138],
    seed=[0,0],
)

for hour in [1,2,3]:

    print()
    print("=" * 80)
    print(f"HOUR {hour}")
    print("=" * 80)

    y = runtime.predict(
        model=model,
        X=X,
        anchor_noise=anchor,
        member=0,
        hour=hour,
    )

    print(
        "mean",
        float(tf.reduce_mean(y))
    )

    print(
        "std",
        float(tf.math.reduce_std(y))
    )

    print(
        "min",
        float(tf.reduce_min(y))
    )

    print(
        "max",
        float(tf.reduce_max(y))
    )

    np.save(
        f"diffusion_hour_{hour:02d}.npy",
        y.numpy(),
    )
