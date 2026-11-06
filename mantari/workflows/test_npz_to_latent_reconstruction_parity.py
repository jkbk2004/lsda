#!/usr/bin/env python3
"""NPZ to Latent Reconstruction Parity Test (Pure Autoencoder Pass)

Tests reconstruction fidelity by passing atmospheric states through the encoder
and decoder without running the forecast/time-advancement transition.
"""

from pathlib import Path
import sys
import numpy as np
import tensorflow as tf
import yaml

from mantari.common import TEST_CONFIG

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SRC_DIR))

import resnet
from mantari.decoder_runtime import DecoderRuntime
from mantari.encoder_runtime import EncoderRuntime
from mantari.ls3dvar.input_builder import build_operational_input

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
# METRICS & CORRELATION CALCULATION
# =====================================================
def compare(name: str, truth: np.ndarray, pred: np.ndarray):
  """Computes and prints RMSE, MAE, BIAS, and Pearson Correlation coefficient."""
  diff = pred - truth
  rmse = np.sqrt(np.mean(diff**2))
  mae = np.mean(np.abs(diff))
  bias = np.mean(diff)

  # Calculate Pearson correlation coefficient across flat arrays
  corr = np.corrcoef(truth.ravel(), pred.ravel())[0, 1]

  print()
  print(name)
  print(f"  RMSE = {rmse:.6f}")
  print(f"  MAE  = {mae:.6f}")
  print(f"  BIAS = {bias:.6f}")
  print(f"  CORR = {corr:.6f}")


# =====================================================
# MAIN EXECUTOR
# =====================================================
def main():
  # 1. Load configuration
  with open(TEST_CONFIG) as f:
    cfg = yaml.safe_load(f)

  print("=" * 80)
  print("LOAD MODEL")
  print("=" * 80)
  model_path = cfg.get("forecast_engine", {}).get("model_path")
  model = tf.keras.models.load_model(
      model_path,
      custom_objects=CUSTOM_OBJECTS,
      compile=False,
      safe_mode=False,
  )

  # 2. Build operational input state from NPZ files
  hrrr = np.load(cfg["hrrr_npz"], allow_pickle=True)
  gfs = np.load(cfg["gfs_npz"], allow_pickle=True)
  X = build_operational_input(hrrr, gfs, lead_hour=1)

  # Extract truth atmospheric channels (first 138 channels)
  truth = X[..., :138]

  print()
  print("=" * 80)
  print("ORIGINAL HRRR STATE")
  print("=" * 80)
  print("shape:", truth.shape)
  print("mean :", float(truth.mean()))
  print("std  :", float(truth.std()))

  # 3. Encoder Pass
  print()
  print("=" * 80)
  print("ENCODER PASS")
  print("=" * 80)
  encoder = EncoderRuntime(model)
  latent = encoder.encode(X)
  print("shape:", latent.shape)
  print("latent mean:", float(latent.mean()))
  print("latent std :", float(latent.std()))

  # 4. Decoder Pass (Pure Autoencoder Reconstruction without forecast step)
  print()
  print("=" * 80)
  print("DECODER RECONSTRUCTION (NO FORECAST STEP)")
  print("=" * 80)
  decoder = DecoderRuntime(model)
  x_recon = decoder.decode(latent)

  if hasattr(x_recon, "numpy"):
    x_recon = x_recon.numpy()

  print("reconstructed shape:", x_recon.shape)

  # Trim reconstructed channels if necessary to match the ground truth atmospheric state shape
  if x_recon.shape[-1] != truth.shape[-1]:
    x_recon_eval = x_recon[..., : truth.shape[-1]]
  else:
    x_recon_eval = x_recon

  # 5. Full State Parity Metrics
  print()
  print("=" * 80)
  print("FULL STATE PARITY")
  print("=" * 80)
  compare("reconstructed x0 vs original NPZ state", truth, x_recon_eval)

  # 6. Specific Atmospheric Channel Parity
  CHANNELS = [
      ("T2M (2m Temperature)", 123),
      ("D2M (2m Dewpoint)", 128),
      ("PRES (Surface Pressure)", 120),
  ]

  print()
  print("=" * 80)
  print("CHANNEL PARITY & CORRELATION")
  print("=" * 80)
  for name, ch in CHANNELS:
    if ch < truth.shape[-1]:
      compare(name, truth[..., ch], x_recon_eval[..., ch])

  print()
  print("=" * 80)
  print("DONE")
  print("=" * 80)


if __name__ == "__main__":
  main()
