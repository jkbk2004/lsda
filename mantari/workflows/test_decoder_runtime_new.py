#!/usr/bin/env python3
"""
Compare DecoderRuntime against the reference full model.

Run:
    python -m mantari.workflows.test_decoder_runtime_new --list-layers
    python -m mantari.workflows.test_decoder_runtime_new
"""
from mantari.common import *
import sys
sys.path.insert(0, str(SRC_DIR))

import yaml
import numpy as np
import tensorflow as tf
import resnet

from mantari.decoder_runtime import DecoderRuntime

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

PROCESSOR_LAYER = "processor_13_res_14_relu"  # verify with --list-layers
ATOL, RTOL = 1e-4, 1e-4        # loosen to ~1e-2 if the model uses mixed precision


def load_config():
    with open(TEST_CONFIG) as f:
        return yaml.safe_load(f)


def build_operational_input(hrrr_npz, gfs_npz):
    hrrr = np.load(hrrr_npz, allow_pickle=True)
    gfs = np.load(gfs_npz, allow_pickle=True)

    model_input_hrrr = hrrr["model_input"]
    model_input_gfs = gfs["model_input"]

    predicted_channels = (
        len(hrrr["pl_vars"]) * len(hrrr["levels"])
        + len(hrrr["sfc_vars"])
    )

    nlat = model_input_hrrr.shape[1]
    nlon = model_input_hrrr.shape[2]

    rand_channel = np.ones((1, nlat, nlon, predicted_channels), dtype=np.float32)
    date_channel = np.ones((1, nlat, nlon, 7), dtype=np.float32)
    step_channel = np.ones((1, nlat, nlon, 1), dtype=np.float32)
    lead_channel = np.ones((1, nlat, nlon, 1), dtype=np.float32)

    X = np.concatenate(
        [
            model_input_hrrr[:, :, :, :predicted_channels],
            model_input_gfs[0:1, :, :, :],
            rand_channel,
            model_input_hrrr[:, :, :, predicted_channels:],
            date_channel,
            step_channel,
            lead_channel,
        ],
        axis=-1,
    )
    return X.astype(np.float32)


def to_np(t):
    return np.asarray(t.numpy() if hasattr(t, "numpy") else t, dtype=np.float32)


def compare(name, got, ref):
    got, ref = to_np(got), to_np(ref)
    if got.shape != ref.shape:
        print(f"FAIL  {name:8s} shape {got.shape} != {ref.shape}")
        return False
    diff = np.abs(got - ref)
    ok = np.allclose(got, ref, atol=ATOL, rtol=RTOL)
    print(
        f"{'PASS' if ok else 'FAIL'}  {name:8s} shape={got.shape} "
        f"max_abs={diff.max():.3e} mean_abs={diff.mean():.3e}"
    )
    return ok


def main():
    print("=" * 80)
    print("LOAD MODEL")
    print("=" * 80)
    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects=CUSTOM_OBJECTS,
        compile=False,
        safe_mode=False,
    )

    if "--list-layers" in sys.argv:
        for l in model.layers:
            print(f"{l.name:40s} {type(l).__name__}")
        return

    cfg = load_config()
    X = build_operational_input(cfg["hrrr_npz"], cfg["gfs_npz"])
    print("Input shape:", X.shape)

    dec0 = model.get_layer("decoder_0_recomp")
    dec1 = model.get_layer("decoder_1_recomp")
    dec2 = model.get_layer("decoder_2_recomp")
    refine = model.get_layer("output_refine_recomp")

    # Each decoder layer is called as layer([concat_input, time_vec]),
    # so .input is a list: [concat_input, time_vec].
    print("dec0.input:", dec0.input)

    print()
    print("=" * 80)
    print("REFERENCE FORWARD PASS")
    print("=" * 80)
    ref_model = tf.keras.Model(
        inputs=model.input,
        outputs=[
            model.get_layer(PROCESSOR_LAYER).output,  # 0 processor_output
            dec0.input[0],                            # 1 concat(up(proc), skip1)
            dec1.input[0],                            # 2 concat(up(d0), skip0)
            dec2.input[0],                            # 3 concat(up(d1), processed)
            dec0.input[1],                            # 4 time_vec
            dec0.output,                              # 5 d0
            dec1.output,                              # 6 d1
            dec2.output,                              # 7 d2
            refine.output,                            # 8 refine
        ],
    )
    (proc_out, in0, in1, in2, time_vec,
     r_d0, r_d1, r_d2, r_refine) = [
        to_np(t) for t in ref_model(X, training=False)
    ]

    # Concat order is [features, skip] along the last axis.
    skip1 = in0[..., proc_out.shape[-1]:]
    skip0 = in1[..., r_d0.shape[-1]:]
    processed = in2[..., r_d1.shape[-1]:]

    print("proc_out ", proc_out.shape)
    print("skip1    ", skip1.shape)
    print("skip0    ", skip0.shape)
    print("processed", processed.shape)
    print("time_vec ", time_vec.shape)

    print()
    print("=" * 80)
    print("DECODER RUNTIME")
    print("=" * 80)
    out = DecoderRuntime(model).decode_features(
        tf.constant(proc_out),
        tf.constant(skip1),
        tf.constant(skip0),
        tf.constant(processed),
        tf.constant(time_vec),
    )

    print()
    print("=" * 80)
    print("COMPARISON")
    print("=" * 80)
    results = [
        compare("d0", out["d0"], r_d0),
        compare("d1", out["d1"], r_d1),
        compare("d2", out["d2"], r_d2),
        compare("refine", out["refine"], r_refine),
    ]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
