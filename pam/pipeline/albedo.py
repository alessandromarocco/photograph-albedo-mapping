"""
Albedo processing of a georeferenced stack for Photograph Albedo Mapping (PAM).

From the projected digital numbers of one acquisition to the spectral and broadband
albedo maps (report §4.3-4.7):
irradiance -> channel irradiance -> radiance -> Lambertian albedo -> anisotropy correction
-> spectral inversion -> broadband albedo.
"""

# Standard library imports
from dataclasses import dataclass

# Third-party library imports
import numpy as np

# Local application imports
from pam.geometry.solar import solar_position
from pam.inversion.bands import resample_irradiance
from pam.inversion.broadband import broadband_albedo
from pam.inversion.retrieval import LUTInversion, build_image_lut
from pam.radiometry.anisotropy import make_observation_geometry
from pam.radiometry.atmosphere import compute_global_irradiance
from pam.radiometry.calibration import convolve_irradiance, dn_to_radiance, lambertian_albedo


@dataclass(frozen=True)
class AlbedoProducts:
    """
    Albedo products of one acquisition.

    Attributes:
        time_utc (datetime): Acquisition time.
        sun (SunPosition): Solar position at the DEM centre.
        wavelengths (dict): Band name -> channel peak wavelength (µm), in increasing order.
        lambertian (dict): Band name -> Lambertian albedo map (Eq. 4.8).
        spectral (dict): Band name -> spectral albedo map after anisotropy correction (Eq. 4.9).
        inversion (InversionResult): Retrieved surface parameters, RMSE and LUT rows.
        bba (numpy.ndarray): Broadband albedo map (Eq. 2.4).
        lut_metadata (dict): Provenance of the image LUT.
    """
    time_utc: object
    sun: object
    wavelengths: dict
    lambertian: dict
    spectral: dict
    inversion: object
    bba: np.ndarray
    lut_metadata: dict


def process_stack(context, stack, time_utc):
    """
    Computes the albedo products of a georeferenced stack.

    Args:
        context (SiteContext): Site context.
        stack (ProjectedStack): Projected digital numbers of all channels.
        time_utc (datetime): Timezone-aware acquisition time.

    Returns:
        AlbedoProducts: Albedo maps and inversion results.
    """
    dem = context.dem
    sun = solar_position(time_utc, context.lat_center, context.lon_center)

    # Incident irradiance on each pixel (Eq. 4.7) and per channel (Eq. 4.4)
    e_global, wavelengths = compute_global_irradiance(
        dem, time_utc, context.irradiance_model,
        context.slope, context.aspect, context.sky_view, sun,
    )
    e_bands = convolve_irradiance(e_global, wavelengths, context.rsr)

    # Lambertian albedo (Eq. 4.8) and anisotropy correction (Eq. 4.9), per camera geometry
    surface = np.full(dem.data.shape, context.surface)
    geometries = {
        name: make_observation_geometry(cam.view_zenith, cam.view_azimuth, sun,
                                        context.slope, context.aspect)
        for name, cam in context.cameras.items()
    }
    lambertian, spectral = {}, {}
    for band_name, band in context.bands.items():
        radiance = dn_to_radiance(stack.get_channel_data(band.wavelength), band)
        lambertian[band_name] = lambertian_albedo(radiance, e_bands[band_name])
        spectral[band_name] = context.anisotropy_model.correct(
            lambertian[band_name], band.wavelength,
            geometries[context.band_camera[band_name]], surface,
        )

    # Flat-terrain irradiance at the DEM centre: weights the image LUT channels
    x_center, y_center = dem.get_center_coordinates()
    elevation = float(dem.get_elevation_from_coordinates(x_center, y_center))
    flat_wl, flat_dir, flat_dif = context.irradiance_model.spectrum(
        elevation, time_utc, context.lat_center, context.lon_center)
    flat_irradiance = flat_dir + flat_dif

    # Spectral inversion with a LUT at the exact solar zenith (§4.7)
    model = context.forward_model
    lut = build_image_lut(model, context.inversion, context.rsr, sun.zenith,
                          resample_irradiance(flat_wl, flat_irradiance, model.wavelengths))
    inversion = LUTInversion(lut, context.inversion.inversion_bands).invert(spectral)

    # Broadband albedo (Eq. 2.4): per-pixel topographic irradiance or flat-terrain spectrum
    if context.config.irradiance_mode == "pixel":
        bba = broadband_albedo(model, lut, inversion, wavelengths, e_global)
    else:
        bba = broadband_albedo(model, lut, inversion, flat_wl, flat_irradiance)

    return AlbedoProducts(time_utc=time_utc, sun=sun,
                          wavelengths={name: band.wavelength for name, band in context.bands.items()},
                          lambertian=lambertian, spectral=spectral,
                          inversion=inversion, bba=bba, lut_metadata=lut.metadata)
