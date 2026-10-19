from __future__ import annotations

from mantari.processor_runtime_tf import (
    ProcessorRuntimeTF,
)

from mantari.decoder_runtime_tf import (
    DecoderRuntimeTF,
)

from mantari.tail_model_runtime_tf import (
    TailModelRuntimeTF,
)


class FullLatentForecastRuntimeTF:

    def __init__(self, model):

        self.processor = (
            ProcessorRuntimeTF(
                model
            )
        )

        self.decoder = (
            DecoderRuntimeTF(
                model
            )
        )

        self.tail = (
            TailModelRuntimeTF()
        )

    def forecast_only(
        self,
        latent,
        state,
    ):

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

        return forecast
