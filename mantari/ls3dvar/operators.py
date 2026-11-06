import numpy as np
import tensorflow as tf

#
# Forecast channels
#
PRES_CHANNEL = 120
MSLMA_CHANNEL = 121

T2M_CHANNEL = 123
D2M_CHANNEL = 128

#
# Normalization statistics
# net-diffusion/normalize-stats.nc
#
PRES_MEAN = 96069.5
PRES_STD = 571.6757

MSLMA_MEAN = 99621.234
MSLMA_STD = 617.72125

T2M_MEAN = 288.07220458984375
T2M_STD = 8.021387

D2M_MEAN = 281.51956
D2M_STD = 8.593886

#
# Hydrostatic constants
#
G = 9.80665          # m s-2
RD = 287.05          # J kg-1 K-1
LAPSE = 0.0065       # K m-1, standard atmosphere


def gather_points(
    field,
    obs_y,
    obs_x,
):
    """
    Sample model field at observation locations.
    """

    return tf.gather_nd(
        field[0],
        tf.stack(
            [
                obs_y,
                obs_x,
            ],
            axis=1,
        ),
    )


def t2m_observation_operator(
    forecast,
    obs_y,
    obs_x,
):
    """
    2-m temperature (K)
    """

    t2m = (
        forecast[..., T2M_CHANNEL]
        * T2M_STD
        + T2M_MEAN
    )

    return gather_points(
        t2m,
        obs_y,
        obs_x,
    )


def d2m_observation_operator(
    forecast,
    obs_y,
    obs_x,
):
    """
    2-m dewpoint (K)
    """

    d2m = (
        forecast[..., D2M_CHANNEL]
        * D2M_STD
        + D2M_MEAN
    )

    return gather_points(
        d2m,
        obs_y,
        obs_x,
    )


def pres_observation_operator(
    forecast,
    obs_y,
    obs_x,
):
    """
    Surface pressure (Pa) at the MODEL surface, no height correction.
    """

    pres = (
        forecast[..., PRES_CHANNEL]
        * PRES_STD
        + PRES_MEAN
    )

    return gather_points(
        pres,
        obs_y,
        obs_x,
    )


def mslp_observation_operator(
    forecast,
    obs_y,
    obs_x,
):
    """
    Mean sea-level pressure (Pa)
    """

    mslp = (
        forecast[..., MSLMA_CHANNEL]
        * MSLMA_STD
        + MSLMA_MEAN
    )

    return gather_points(
        mslp,
        obs_y,
        obs_x,
    )


# =====================================================
# STATION-HEIGHT CORRECTED PRESSURE
# =====================================================

def station_height_offsets(observations, obs_y, obs_x, orog):
    """
    dz = station elevation - model terrain (m), one value per observation.

    observations : list of SurfaceObservation (elevation may be None)
    orog         : (H, W) model terrain height [m] (hrrr npz OROG_raw)

    Missing station elevation -> dz = 0 (no correction).
    """
    iy = np.asarray(obs_y)
    ix = np.asarray(obs_x)
    z_model = np.asarray(orog, np.float64)[iy, ix]
    z_stn = np.array(
        [np.nan if o.elevation is None else o.elevation for o in observations],
        np.float64,
    )
    missing = ~np.isfinite(z_stn)
    dz = np.where(missing, 0.0, z_stn - z_model)
    return dz.astype(np.float32), int(missing.sum())


def make_station_pressure_operator(dz):
    """
    Returns H(forecast, obs_y, obs_x) giving model pressure at the STATION
    elevation:

        p_stn = p_sfc * exp( -g dz / (Rd Tv) )

        Tv = (T2M - LAPSE * dz/2) (1 + 0.608 q),  q from model D2M and p_sfc

    dz (n_obs,) must be in the same order as obs_y / obs_x. Fully
    differentiable (p_sfc, T2M, D2M all come from the state).
    """
    dz = tf.constant(np.asarray(dz, np.float32))

    def operator(forecast, obs_y, obs_x):
        p = gather_points(forecast[..., PRES_CHANNEL] * PRES_STD + PRES_MEAN, obs_y, obs_x)
        t = gather_points(forecast[..., T2M_CHANNEL] * T2M_STD + T2M_MEAN, obs_y, obs_x)
        td = gather_points(forecast[..., D2M_CHANNEL] * D2M_STD + D2M_MEAN, obs_y, obs_x)

        td_c = td - 273.15
        e = 611.2 * tf.exp(17.67 * td_c / (td_c + 243.5))      # Pa
        q = 0.622 * e / (p - 0.378 * e)

        t_mid = t - LAPSE * 0.5 * dz
        tv = t_mid * (1.0 + 0.608 * q)

        return p * tf.exp(-G * dz / (RD * tv))

    return operator
