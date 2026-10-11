import numpy as np

from mantari.t2m_operator import (
    T2MObservationOperator,
)


class ObservationOperator:

    def __init__(
        self,
        lats,
        lons,
    ):

        self.lats = lats
        self.lons = lons

        self.t2m = T2MObservationOperator(
            lats,
            lons,
        )

        self.forecast_mapper = None

    # =================================================
    # MAPPER
    # =================================================

    def set_forecast_mapper(
        self,
        mapper,
    ):

        self.forecast_mapper = mapper

    # =================================================
    # EXISTING API (legacy)
    # =================================================

    def t2m_hx(
        self,
        forecast,
        observations,
    ):

        return self.t2m.H(

            forecast,

            observations,

            physical=True,
        )

    def H(
        self,
        variable,
        forecast,
        observations,
    ):

        variable = variable.upper()

        if variable == "T2M":

            return self.t2m_hx(
                forecast,
                observations,
            )

        raise ValueError(
            f"Unsupported variable: {variable}"
        )

    # =================================================
    # SPATIAL COEFFICIENT FIELD
    # =================================================

    def H_spatial_coefficients(

        self,

        coeff_field,

        observations,

        variable="T2M",
    ):

        if self.forecast_mapper is None:

            raise RuntimeError(
                "forecast_mapper not set"
            )

        forecast = self.forecast_mapper.from_spatial_coefficients(
            coeff_field
        )

        return self.H(

            variable,

            forecast,

            observations,
        )

    # =================================================
    # GLOBAL COEFFICIENT API
    # =================================================

    def H_coefficients(

        self,

        coefficients,

        observations,

        variable="T2M",
    ):

        if self.forecast_mapper is None:

            raise RuntimeError(
                "forecast_mapper not set"
            )

        forecast = self.forecast_mapper(
            coefficients
        )

        return self.H(

            variable,

            forecast,

            observations,
        )

    # =================================================
    # INNOVATION
    # =================================================

    def innovation(

        self,

        variable,

        forecast,

        observations,

        values,
    ):

        hx = self.H(

            variable,

            forecast,

            observations,
        )

        values = np.asarray(
            values,
            dtype=np.float32,
        )

        return (
            hx
            - values
        )

    # =================================================
    # SUMMARY
    # =================================================

    def summary(self):

        print()
        print("=" * 80)
        print("OBSERVATION OPERATOR")
        print("=" * 80)

        print(
            "variables:",
            ["T2M"],
        )

        print(
            "forecast mapper:",
            self.forecast_mapper
            is not None,
        )
