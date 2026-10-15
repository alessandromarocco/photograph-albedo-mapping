"""
Solar geometry module for Photograph Albedo Mapping (PAM).

Single source of the solar position used by the irradiance topographic correction, the
anisotropy correction and the BioSNICAR LUT selection.
"""

# Standard library imports
from typing import NamedTuple

# Third-party library imports
import pandas as pd
from pvlib.solarposition import get_solarposition


class SunPosition(NamedTuple):
    """Solar position in degrees."""
    zenith: float   # Apparent (refraction-corrected) solar zenith angle
    azimuth: float  # Solar azimuth, clockwise from North, [0, 360)


def solar_position(time_utc, lat, lon):
    """
    Computes the apparent solar position at a given time and place.

    The apparent zenith includes atmospheric refraction; the difference with the
    geometric zenith is negligible for the high sun of the acquisitions.

    Args:
        time_utc (datetime): Timezone-aware acquisition time.
        lat (float): Latitude in decimal degrees.
        lon (float): Longitude in decimal degrees.

    Returns:
        SunPosition: Apparent solar zenith and solar azimuth, in degrees.
    """
    if time_utc.tzinfo is None:
        raise ValueError("time_utc must be timezone-aware (see pam.io.exif.to_utc).")

    solpos = get_solarposition(pd.DatetimeIndex([time_utc]), lat, lon)
    return SunPosition(
        zenith=float(solpos['apparent_zenith'].iloc[0]),
        azimuth=float(solpos['azimuth'].iloc[0]),
    )
