"""
Incident solar irradiance module for Photograph Albedo Mapping (PAM).

A radiative transfer model computes clear-sky direct and diffuse spectra on a flat,
unshaded surface (report §4.3). The model is interchangeable: any object implementing
the `IrradianceModel` interface can be used. The rest of the chain is model-independent:
interpolation over the DEM elevations and topographic correction (report §4.5).

Irradiance cubes have shape (rows, cols, wavelengths); wavelengths are in µm.
"""

# Standard library imports
import contextlib
import io
import tempfile
from typing import Protocol

# Third-party library imports
import numpy as np
from scipy.interpolate import interp1d
import atmosrt

# Local application imports
from pam.geometry.angles import local_zenith_cosine


class IrradianceModel(Protocol):
    """Interface of a clear-sky spectral irradiance model."""

    def spectrum(self, elevation, time_utc, lat, lon):
        """
        Computes the irradiance spectra on a flat, unshaded horizontal surface.

        Args:
            elevation (float): Surface elevation in meters.
            time_utc (datetime): Timezone-aware acquisition time.
            lat (float): Latitude in decimal degrees.
            lon (float): Longitude in decimal degrees.

        Returns:
            tuple: (wavelengths, e_dir, e_dif), three 1D arrays: wavelengths (µm), direct
                   and diffuse spectral irradiance.
        """
        ...


def standard_pressure(elevation):
    """
    Standard atmosphere pressure (hPa) at an elevation (m), valid in the troposphere.
    """
    return 1013.25 * (1.0 - elevation / 44330.8) ** 5.25588


class SBDARTModel:
    """
    Clear-sky irradiance from the SBDART radiative transfer model (via AtmosRT).

    The elevation enters through the ground pressure only, and SBDART is run with its output
    at its own ground (AtmosRT `elevation`=0, SBDART `ZOUT`). `PBAR` rescales the profile from
    the ground, and the SBDART surface is always at z = 0: giving both the site pressure and
    the site elevation would remove the air below the site twice, along with the water vapour
    and aerosols below the output level (which is also rounded to the 1 km profile grid).

    Attributes:
        config (AtmosphereConfig): SBDART parameters (aerosols, pressure, temperature,
                                   humidity, atmospheric profile, spectral range).
    """

    def __init__(self, config):
        self.config = config

    def spectrum(self, elevation, time_utc, lat, lon):
        """Runs SBDART once; see `IrradianceModel.spectrum`."""
        pressure = self.config.pressure
        if pressure is None:
            pressure = standard_pressure(elevation)

        # AtmosRT runs SBDART in a working folder created in `target` (default: the current
        # directory, which may be read-only or shared): use a private temporary folder
        with tempfile.TemporaryDirectory(prefix="pam_sbdart_") as work_dir:
            spec = self._run(work_dir, pressure, time_utc, lat, lon)

        wavelengths = spec.index.to_numpy(dtype=float)
        e_dir = spec['direct'].to_numpy(dtype=float)
        e_dif = (spec['global'] - spec['direct']).to_numpy(dtype=float)
        return wavelengths, e_dir, e_dif

    def _run(self, work_dir, pressure, time_utc, lat, lon):
        """Runs SBDART in work_dir; returns the AtmosRT spectrum (DataFrame)."""
        model = atmosrt.SBdart(
            atmosrt.settings.pollution[self.config.pollution],
            target=work_dir,
            pressure=pressure,
            temperature=self.config.temperature,
            relative_humidity=self.config.relative_humidity,
            angstroms_exponent=self.config.angstroms_exponent,
            atmosphere=self.config.atmosphere,
            elevation=0,   # output at the ground, see the class docstring
            time=time_utc,
            latitude=lat,
            longitude=lon,
            lower_limit=self.config.lower_limit,
            upper_limit=self.config.upper_limit,
            resolution=self.config.resolution,
        )
        # AtmosRT prints its whole configuration at each run: silence it
        with contextlib.redirect_stdout(io.StringIO()):
            return model.spectrum()


def compute_flat_irradiance(dem, time_utc, model, step_size=500):
    """
    Computes direct and diffuse spectral irradiance maps over a DEM, for flat terrain.

    The model is run for a few elevations spanning the DEM range, and the spectra are
    linearly interpolated at each DEM cell elevation. The location is the DEM center.

    Args:
        dem (DEM): The georeferenced Digital Elevation Model.
        time_utc (datetime): Timezone-aware acquisition time.
        model (IrradianceModel): Clear-sky irradiance model.
        step_size (float): Maximum elevation step between model runs, in meters.

    Returns:
        tuple: (e_dir_map, e_dif_map, wavelengths), maps of shape (rows, cols, wavelengths).
    """
    elevations = dem.get_look_up_table(step_size=step_size)
    x_center, y_center = dem.get_center_coordinates()
    lon_center, lat_center = dem.convert_coordinates_to_lon_lat(x_center, y_center)

    e_dir_list, e_dif_list = [], []
    for elevation in elevations:
        wavelengths, e_dir, e_dif = model.spectrum(elevation, time_utc, lat_center, lon_center)
        e_dir_list.append(e_dir)
        e_dif_list.append(e_dif)

    f_e_dir = interp1d(elevations, e_dir_list, axis=0, kind='linear', fill_value="extrapolate")
    f_e_dif = interp1d(elevations, e_dif_list, axis=0, kind='linear', fill_value="extrapolate")

    # Interpolating on the 2D DEM appends the spectral axis last: (rows, cols, wavelengths)
    return f_e_dir(dem.data), f_e_dif(dem.data), wavelengths


def compute_illumination_cosine(slope, aspect, solar_zenith, solar_azimuth):
    """
    Cosine of the local illumination angle on tilted terrain (report Eq. 4.6):

    cos(theta_sc) = cos(theta_n) cos(theta_s) + sin(theta_n) sin(theta_s) cos(phi_n - phi_s)

    Args:
        slope (numpy.ndarray): Terrain slope theta_n, in radians.
        aspect (numpy.ndarray): Terrain aspect phi_n (clockwise from North), in radians.
        solar_zenith (float): Solar zenith angle theta_s, in degrees.
        solar_azimuth (float): Solar azimuth phi_s (clockwise from North), in degrees.

    Returns:
        numpy.ndarray: cos(theta_sc), clipped at 0 where the surface does not see the sun.
    """
    cos_sc = local_zenith_cosine(slope, aspect, np.radians(solar_zenith), np.radians(solar_azimuth))
    return np.maximum(cos_sc, 0.0)


def apply_topographic_correction(e_dir, e_dif, cos_sc, sky_view):
    """
    Corrects flat-terrain irradiance for the local topography (report Eq. 4.7).

    The direct beam is scaled by the illumination cosine and the diffuse irradiance by
    the sky-view factor.

    Args:
        e_dir (numpy.ndarray): Direct spectral irradiance, shape (rows, cols, wavelengths).
        e_dif (numpy.ndarray): Diffuse spectral irradiance, shape (rows, cols, wavelengths).
        cos_sc (numpy.ndarray): Illumination cosine, shape (rows, cols).
        sky_view (numpy.ndarray): Sky-view factor in [0, 1], shape (rows, cols).

    Returns:
        tuple: (e_dir_topo, e_dif_topo), shape (rows, cols, wavelengths).
    """
    return e_dir * cos_sc[:, :, np.newaxis], e_dif * sky_view[:, :, np.newaxis]


def compute_global_irradiance(dem, time_utc, model, slope, aspect, sky_view, sun):
    """
    Topographically corrected global spectral irradiance (report Eq. 4.7):

    E_global,topo = E_direct * cos(theta_sc) + E_diffuse * V_sky

    Args:
        dem (DEM): The georeferenced Digital Elevation Model.
        time_utc (datetime): Timezone-aware acquisition time.
        model (IrradianceModel): Clear-sky irradiance model.
        slope (numpy.ndarray): Terrain slope, in radians.
        aspect (numpy.ndarray): Terrain aspect (clockwise from North), in radians.
        sky_view (numpy.ndarray): Sky-view factor in [0, 1].
        sun (SunPosition): Solar position at `time_utc` (pam.geometry.solar).

    Returns:
        tuple: (e_global_map, wavelengths), map of shape (rows, cols, wavelengths).
    """
    e_dir, e_dif, wavelengths = compute_flat_irradiance(dem, time_utc, model)
    cos_sc = compute_illumination_cosine(slope, aspect, sun.zenith, sun.azimuth)
    e_dir, e_dif = apply_topographic_correction(e_dir, e_dif, cos_sc, sky_view)
    return e_dir + e_dif, wavelengths
