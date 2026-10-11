import numpy as np

# =====================================================
# T2M FORECAST CHANNEL
# =====================================================

T2M_CHANNEL = 123

# =====================================================
# NORMALIZATION
# =====================================================

#
# normalize-stats.nc
#
# T2M:
#
# mean = 288.0722
# std  =   8.021387
#

T2M_MEAN = 288.0722
T2M_STD = 8.021387

# =====================================================
# OBSERVATION
# =====================================================

class T2MObservation:

    def __init__(
        self,
        station,
        lat,
        lon,
        value,
        error=1.0,
    ):
        self.station = station
        self.lat = lat
        self.lon = lon
        self.value = value
        self.error = error


# =====================================================
# OPERATOR
# =====================================================

class T2MObservationOperator:

    def __init__(
        self,
        grid_lats,
        grid_lons,
        t2m_channel=T2M_CHANNEL,
    ):

        self.grid_lats = grid_lats
        self.grid_lons = grid_lons

        self.t2m_channel = t2m_channel

        self.ny = grid_lats.shape[0]
        self.nx = grid_lats.shape[1]

    # -------------------------------------------------
    # normalization
    # -------------------------------------------------

    def denormalize_t2m(
        self,
        t2m_norm,
    ):

        return (
            t2m_norm * T2M_STD
            + T2M_MEAN
        )

    def normalize_t2m(
        self,
        t2m_phys,
    ):

        return (
            t2m_phys - T2M_MEAN
        ) / T2M_STD

    # -------------------------------------------------
    # nearest grid point
    # -------------------------------------------------

    def nearest_gridpoint(
        self,
        lat,
        lon,
    ):

        dist2 = (
            (self.grid_lats - lat) ** 2
            +
            (self.grid_lons - lon) ** 2
        )

        idx = np.argmin(
            dist2
        )

        iy, ix = np.unravel_index(
            idx,
            dist2.shape,
        )

        return iy, ix

    # -------------------------------------------------
    # extract T2M field
    # -------------------------------------------------

    def t2m_field(
        self,
        forecast,
        physical=True,
    ):

        field = forecast[
            0,
            :,
            :,
            self.t2m_channel,
        ]

        if physical:

            field = self.denormalize_t2m(
                field
            )

        return field

    # -------------------------------------------------
    # sample station
    # -------------------------------------------------

    def sample_station(
        self,
        forecast,
        station,
        physical=True,
    ):

        field = self.t2m_field(
            forecast,
            physical=physical,
        )

        iy, ix = self.nearest_gridpoint(
            station.lat,
            station.lon,
        )

        return float(
            field[iy, ix]
        )

    # -------------------------------------------------
    # observation operator
    # -------------------------------------------------

    def H(
        self,
        forecast,
        stations,
        physical=True,
    ):

        values = []

        for station in stations:

            values.append(
                self.sample_station(
                    forecast,
                    station,
                    physical=physical,
                )
            )

        return np.array(
            values,
            dtype=np.float64,
        )

    # -------------------------------------------------
    # innovations
    # -------------------------------------------------

    def innovations(
        self,
        forecast,
        stations,
        physical=True,
    ):

        hx = self.H(
            forecast,
            stations,
            physical=physical,
        )

        y = np.array(
            [
                s.value
                for s in stations
            ],
            dtype=np.float64,
        )

        return y - hx

    # -------------------------------------------------
    # diagnostics
    # -------------------------------------------------

    def print_station_mapping(
        self,
        stations,
    ):

        print()
        print("=" * 60)
        print("STATION MAPPING")
        print("=" * 60)

        for station in stations:

            iy, ix = self.nearest_gridpoint(
                station.lat,
                station.lon,
            )

            print(
                f"{station.station:6s} "
                f"lat={station.lat:8.3f} "
                f"lon={station.lon:9.3f} "
                f"-> "
                f"grid({iy},{ix})"
            )

    # -------------------------------------------------
    # observation report
    # -------------------------------------------------

    def print_comparison(
        self,
        forecast,
        stations,
    ):

        model = self.H(
            forecast,
            stations,
            physical=True,
        )

        obs = np.array(
            [
                s.value
                for s in stations
            ]
        )

        innov = obs - model

        print()
        print("=" * 80)
        print("T2M OBSERVATION COMPARISON")
        print("=" * 80)

        for i, station in enumerate(stations):

            print(
                f"{station.station:6s} "
                f"OBS={obs[i]:8.2f}K "
                f"MODEL={model[i]:8.2f}K "
                f"OMB={innov[i]:8.2f}K"
            )

        print()

        print(
            "Mean Innovation:",
            float(np.mean(innov))
        )

        print(
            "RMSE:",
            float(
                np.sqrt(
                    np.mean(
                        innov ** 2
                    )
                )
            )
        )
