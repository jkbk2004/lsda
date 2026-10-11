from __future__ import annotations


from mantari.processor_runtime_v2 import (
    ProcessorRuntimeV2,
)

from mantari.decoder_runtime import (
    DecoderRuntime,
)

from mantari.tail_model_runtime import (
    TailModelRuntime,
)


class FullLatentForecastRuntime:

    def __init__(self, model):

        self.processor = (
            ProcessorRuntimeV2(model)
        )

        self.decoder = (
            DecoderRuntime(model)
        )

        self.tail = (
            TailModelRuntime()
        )

    def forecast_from_latent(
        self,
        latent,
        state,
    ):
        """
        Full standalone pipeline

        latent
            ↓
        processor
            ↓
        processor_output
            ↓
        decoder
            ↓
        output_refine
            ↓
        tail
            ↓
        forecast

        Parameters
        ----------
        latent : ndarray
            shape=(1,34,31,256)

        state : dict
            contains:

                skip0
                skip1
                processed
                time_vec
                diff_inputs_scaled
                noised_input_slice

        Returns
        -------
        dict
        """

        processor_output = (
            self.processor.run(
                latent,
                state["time_vec"],
            )
        )

        decoder_out = (
            self.decoder.decode_features(
                processor_output,
                state["skip1"],
                state["skip0"],
                state["processed"],
                state["time_vec"],
            )
        )

        forecast = (
            self.tail.forecast(
                decoder_out["refine"],
                state["diff_inputs_scaled"],
                state["noised_input_slice"],
            )
        )

        return {

            "processor_output":
                processor_output,

            "decoder_output":
                decoder_out["d2"],

            "output_refine":
                decoder_out["refine"],

            "forecast":
                forecast,
        }

    def forecast_only(
        self,
        latent,
        state,
    ):

        return self.forecast_from_latent(
            latent,
            state,
        )["forecast"]
