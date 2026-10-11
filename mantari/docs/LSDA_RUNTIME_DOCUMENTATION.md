# LSDA Runtime Architecture Documentation

## Overview

This document describes the fully reconstructed standalone HRRRCast latent-space forecast pipeline.

```text
latent
 ↓
ProcessorRuntimeV2
 ↓
processor_output
 ↓
DecoderRuntime
 ↓
output_refine
 ↓
TailModelRuntimeV2
 ↓
forecast
```

## Final Status

- EncoderRuntime: Validated
- ProcessorRuntimeV2: Validated
- DecoderRuntime: Validated
- TailModelRuntimeV2: Validated
- Full Latent→Forecast Pipeline: Validated

## Latent State

```text
encoder_2_maxpooling
shape=(34,31,256)
269,824 variables
```

## Validation Results

### ProcessorRuntimeV2

```text
RMSE = 0.0
MAX ABS = 0.0
```

### DecoderRuntime

```text
RMSE ≈ 1e-6
```

### TailModelRuntimeV2

```text
RMSE = 0.0
```

### Full Latent Forecast Pipeline

```text
forecast_ref == forecast_runtime
RMSE = 0.0
MAX ABS = 0.0
```

## LSDA Control Variable

Use latent space:

```text
latent
(34,31,256)
```

Covariance, PCA, EOFs, and variational minimization should operate in latent space.

## Runtime Inventory

```text
encoder_runtime.py
processor_runtime_v2.py
decoder_runtime.py
tail_model_runtime.py
full_latent_forecast_runtime.py
```

## Conclusion

The HRRRCast latent-to-forecast pipeline has been reconstructed and validated outside the operational graph. The project is ready for latent archive generation, PCA, covariance estimation, and LSDA experimentation.
