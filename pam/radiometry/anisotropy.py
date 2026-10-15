"""
Anisotropy correction module for Photograph Albedo Mapping (PAM).

Snow and ice do not reflect light equally in all directions, so the Lambertian albedo
retrieved from one viewing direction (report Eq. 4.8) must be corrected to obtain the
spectral albedo (report §4.6). The correction model is interchangeable: any object
implementing the `AnisotropyModel` interface can be used. The current model is the
parameterization of Ren et al. (2021).

All angles are in radians; azimuths are clockwise from North and both the camera and the
sun azimuths are seen from the pixel.
"""

# Standard library imports
import warnings
from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol

# Third-party library imports
import numpy as np
import pandas as pd

# Local application imports
from pam.geometry.angles import local_zenith_cosine


class Surface(IntEnum):
    """Surface classes of a classification map."""
    OTHER = 0  # Rock, debris, unclassified: no anisotropy correction
    ICE = 1
    SNOW = 2


@dataclass(frozen=True)
class ObservationGeometry:
    """
    Sun-surface-camera geometry of each pixel, in radians.

    Attributes are scalars or arrays broadcastable to the map shape. The viewing angles
    are specific to each camera.
    """
    view_zenith: np.ndarray
    view_azimuth: np.ndarray
    sun_zenith: np.ndarray
    sun_azimuth: np.ndarray
    slope: np.ndarray
    aspect: np.ndarray


def make_observation_geometry(view_zenith_deg, view_azimuth_deg, sun, slope, aspect):
    """
    Builds an ObservationGeometry from the usual PAM outputs.

    Args:
        view_zenith_deg (numpy.ndarray): Viewing zenith angles in degrees
                                         (pam.geometry.angles.compute_viewing_angles).
        view_azimuth_deg (numpy.ndarray): Viewing azimuth angles in degrees.
        sun (SunPosition): Solar position in degrees (pam.geometry.solar.solar_position).
        slope (numpy.ndarray): Terrain slope in radians (pam.geometry.topography).
        aspect (numpy.ndarray): Terrain aspect in radians.

    Returns:
        ObservationGeometry: The geometry in radians.
    """
    return ObservationGeometry(
        view_zenith=np.radians(view_zenith_deg),
        view_azimuth=np.radians(view_azimuth_deg),
        sun_zenith=np.radians(sun.zenith),
        sun_azimuth=np.radians(sun.azimuth),
        slope=slope,
        aspect=aspect,
    )


def topographic_zenith_angles(geometry):
    """
    Viewing and solar zenith angles relative to the local surface normal
    (Ren et al. 2021, Eq. 3a and 3b).

    Args:
        geometry (ObservationGeometry): Observation geometry.

    Returns:
        tuple: (theta_vc, theta_sc) in radians.
    """
    cos_vc = local_zenith_cosine(geometry.slope, geometry.aspect,
                                 geometry.view_zenith, geometry.view_azimuth)
    cos_sc = local_zenith_cosine(geometry.slope, geometry.aspect,
                                 geometry.sun_zenith, geometry.sun_azimuth)
    return np.arccos(np.clip(cos_vc, -1.0, 1.0)), np.arccos(np.clip(cos_sc, -1.0, 1.0))


class AnisotropyModel(Protocol):
    """Interface of an anisotropy correction model."""

    def correct(self, albedo_lamb, wavelength, geometry, surface):
        """
        Converts a Lambertian albedo map into a spectral albedo map.

        Args:
            albedo_lamb (numpy.ndarray): Lambertian albedo of one channel (report Eq. 4.8).
            wavelength (float): Central wavelength of the channel, in µm.
            geometry (ObservationGeometry): Observation geometry of the channel's camera.
            surface (numpy.ndarray): Surface class of each pixel (`Surface` values).

        Returns:
            numpy.ndarray: Spectral albedo, same shape as `albedo_lamb`.
        """
        ...


class LambertianModel:
    """No anisotropy correction: the surface is assumed Lambertian (R = 1)."""

    def correct(self, albedo_lamb, wavelength, geometry, surface):
        """Returns a copy of the Lambertian albedo; see `AnisotropyModel.correct`."""
        return np.array(albedo_lamb, dtype=float)


# ==============================================================================
# REN ET AL. (2021) PARAMETERIZATION
# ==============================================================================

def load_ren2021_coefficients(csv_file):
    """
    Loads the anisotropy coefficients of Ren et al. (2021), Table 4.

    Args:
        csv_file (str or Path): CSV file with the columns surface, min_wavelength_nm,
                                max_wavelength_nm, c1, c2, c3 and theta_c (radians).

    Returns:
        pandas.DataFrame: One row per surface and spectral band.
    """
    return pd.read_csv(csv_file, comment='#')


def select_coefficients(coefficients, surface_name, wavelength_nm):
    """
    Selects the coefficients of the spectral band containing a wavelength.

    Outside the calibrated bands, the closest band is used and a warning gives the distance.

    Args:
        coefficients (pandas.DataFrame): Table from `load_ren2021_coefficients`.
        surface_name (str): 'ice' or 'snow'.
        wavelength_nm (float): Wavelength in nm.

    Returns:
        dict: The c1, c2, c3 and theta_c coefficients.
    """
    table = coefficients[coefficients['surface'] == surface_name]
    if table.empty:
        raise ValueError(f"No anisotropy coefficients for surface '{surface_name}'.")

    # Distance to each band: 0 inside the band, distance to the closest bound outside
    distance = np.maximum(table['min_wavelength_nm'] - wavelength_nm,
                          wavelength_nm - table['max_wavelength_nm']).clip(lower=0.0)
    row = table.loc[distance.idxmin()]

    if distance.min() > 0:
        warnings.warn(
            f"Wavelength {wavelength_nm:g} nm is outside the calibrated bands for "
            f"'{surface_name}'. Using the closest band {row['min_wavelength_nm']:g}-"
            f"{row['max_wavelength_nm']:g} nm (distance: {distance.min():g} nm).",
            UserWarning,
        )

    return {key: float(row[key]) for key in ('c1', 'c2', 'c3', 'theta_c')}


def ren_p1_snow(theta_vc, theta_sc, phi, c1, c2, c3, theta_c):
    """
    Anisotropy correction term f̃ for snow, scheme P1 (Ren et al. 2021, Table 2).

    g1 = theta_vc², g2 = theta_vc² cos(phi), g3 = theta_vc² cos²(phi)
    f̃ = [c1 (g1 + 1/2 - π²/8) + c2 g2 + c3 (g3 + 1/4 - π²/16)] exp(theta_sc / theta_c)
    """
    g1 = theta_vc**2
    g2 = theta_vc**2 * np.cos(phi)
    g3 = theta_vc**2 * np.cos(phi)**2
    return ((c1 * (g1 + 0.5 - np.pi**2 / 8) + c2 * g2 + c3 * (g3 + 0.25 - np.pi**2 / 16))
            * np.exp(theta_sc / theta_c))


def ren_p2_ice(theta_vc, theta_sc, phi, c1, c2, c3, theta_c):
    """
    Anisotropy correction term f̃ for ice, scheme P2 (Ren et al. 2021, Table 2;
    Greuell and De Ruyter De Wildt 1999).

    g1 = cos(theta_vc), g2 = theta_vc² cos(phi), g3 = theta_vc² cos²(phi)
    f̃ = [c1 (g1 - 2/3) + c2 g2 + c3 (g3 + 1/4 - π²/16)] exp(theta_sc / theta_c)
    """
    g1 = np.cos(theta_vc)
    g2 = theta_vc**2 * np.cos(phi)
    g3 = theta_vc**2 * np.cos(phi)**2
    return ((c1 * (g1 - 2.0 / 3.0) + c2 * g2 + c3 * (g3 + 0.25 - np.pi**2 / 16))
            * np.exp(theta_sc / theta_c))


class Ren2021Model:
    """
    Additive anisotropy correction of Ren et al. (2021): alpha = alpha_Lamb - f̃
    (report Eq. 4.9), with scheme P2 for ice and P1 for snow.

    Attributes:
        coefficients (pandas.DataFrame): Coefficient table (`load_ren2021_coefficients`).
    """

    SCHEMES = {
        Surface.ICE: ('ice', ren_p2_ice),
        Surface.SNOW: ('snow', ren_p1_snow),
    }

    def __init__(self, coefficients):
        self.coefficients = coefficients

    def correction_term(self, wavelength, geometry, surface):
        """
        Anisotropy correction term f̃ of each pixel.

        Args:
            wavelength (float): Central wavelength of the channel, in µm.
            geometry (ObservationGeometry): Observation geometry of the channel's camera.
            surface (numpy.ndarray): Surface class of each pixel (`Surface` values).

        Returns:
            numpy.ndarray: f̃, NaN on pixels without correction (`Surface.OTHER`).
        """
        surface = np.asarray(surface)
        theta_vc, theta_sc = topographic_zenith_angles(geometry)
        phi = geometry.view_azimuth - geometry.sun_azimuth
        theta_vc, theta_sc, phi = (np.broadcast_to(a, surface.shape)
                                   for a in (theta_vc, theta_sc, phi))

        f_tilde = np.full(surface.shape, np.nan)
        for surface_class, (surface_name, scheme) in self.SCHEMES.items():
            mask = surface == surface_class
            if not np.any(mask):
                continue
            coeffs = select_coefficients(self.coefficients, surface_name, wavelength * 1000.0)
            f_tilde[mask] = scheme(theta_vc[mask], theta_sc[mask], phi[mask], **coeffs)

        return f_tilde

    def correct(self, albedo_lamb, wavelength, geometry, surface):
        """
        Spectral albedo alpha = alpha_Lamb - f̃; see `AnisotropyModel.correct`.

        Pixels of class `Surface.OTHER` keep their Lambertian albedo. Values are not
        clipped to [0, 1]: out-of-range albedos are filtered by the later steps.
        """
        albedo = np.array(albedo_lamb, dtype=float)
        f_tilde = self.correction_term(wavelength, geometry, surface)

        corrected = ~np.isnan(f_tilde)
        albedo[corrected] -= f_tilde[corrected]
        return albedo
