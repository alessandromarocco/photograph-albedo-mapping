"""
Site context of a processing run for Photograph Albedo Mapping (PAM).

Everything that does not depend on the acquisition time is computed once per site and
camera setup: DEM, terrain attributes, camera viewsheds and viewing angles, calibrations,
spectral responses and models. The time-dependent processing of each photograph pair
then only uses this context.
"""

# Standard library imports
from dataclasses import dataclass

# Local application imports
from pam.config.settings import AtmosphereConfig, CameraConfig, InversionConfig
from pam.core.camera import Camera
from pam.core.raster import DEM
from pam.geometry.angles import compute_viewing_angles
from pam.geometry.topography import compute_sky_view, compute_slope_aspect
from pam.geometry.viewshed import compute_viewshed
from pam.inversion.forward import BioSNICAREmulator
from pam.radiometry.anisotropy import Ren2021Model, Surface, load_ren2021_coefficients
from pam.radiometry.atmosphere import SBDARTModel
from pam.radiometry.calibration import load_rsr


@dataclass
class CameraContext:
    """A camera with its time-independent geometry."""
    config: CameraConfig
    camera: Camera                 # With its viewshed set
    view_zenith: object            # Viewing zenith angle map (degrees)
    view_azimuth: object           # Viewing azimuth map (degrees, pixel -> camera)


@dataclass
class SiteContext:
    """Time-independent inputs of a processing run."""
    config: object                 # ProcessingConfig
    dem: DEM
    lat_center: float
    lon_center: float
    slope: object                  # Radians
    aspect: object                 # Radians, clockwise from North
    sky_view: object               # Sky-view factor in [0, 1]
    cameras: dict                  # Camera name -> CameraContext
    band_camera: dict              # Band name -> camera name
    bands: dict                    # Band name -> BandConfig, sorted by wavelength
    rsr: dict                      # Band name -> RSR interpolation function
    irradiance_model: object       # IrradianceModel
    anisotropy_model: object       # AnisotropyModel
    forward_model: object          # SpectralAlbedoModel
    inversion: InversionConfig
    inversion_bands: list          # Names of the bands used in the inversion
    surface: Surface               # Surface class of all pixels


def prepare_site_context(config):
    """
    Computes the time-independent inputs of a processing run.

    Args:
        config (ProcessingConfig): Processing configuration.

    Returns:
        SiteContext: The site context.
    """
    dem = DEM.load_tiff(str(config.dem))
    x_center, y_center = dem.get_center_coordinates()
    lon_center, lat_center = dem.convert_coordinates_to_lon_lat(x_center, y_center)
    slope, aspect = compute_slope_aspect(dem)

    cameras, band_camera, bands, rsr = {}, {}, {}, {}
    for name, camera_file in config.cameras.items():
        camera_config = CameraConfig.from_yaml(camera_file)
        camera = Camera(camera_config, dem)
        camera.set_vsh(compute_viewshed(dem, camera))
        view_azimuth, view_zenith = compute_viewing_angles(dem, camera)
        cameras[name] = CameraContext(camera_config, camera, view_zenith, view_azimuth)

        bands.update(camera_config.bands)
        band_camera.update({band: name for band in camera_config.bands})
        rsr.update(load_rsr(camera_config.rsr_file, camera_config.bands))

    # All products follow the wavelength order, whatever the order of the camera configs
    bands = dict(sorted(bands.items(), key=lambda item: item[1].wavelength))
    inversion = InversionConfig.from_yaml(config.inversion)
    inversion_bands = list(config.inversion_bands or bands)
    unknown = sorted(set(inversion_bands) - set(bands))
    if unknown:
        raise ValueError(f"inversion_bands: unknown bands {unknown}, cameras have {list(bands)}.")

    return SiteContext(
        config=config,
        dem=dem,
        lat_center=lat_center,
        lon_center=lon_center,
        slope=slope,
        aspect=aspect,
        sky_view=compute_sky_view(dem),
        cameras=cameras,
        band_camera=band_camera,
        bands=bands,
        rsr=rsr,
        irradiance_model=SBDARTModel(AtmosphereConfig.from_yaml(config.atmosphere)),
        anisotropy_model=Ren2021Model(load_ren2021_coefficients(config.anisotropy_coefficients)),
        forward_model=BioSNICAREmulator.from_file(config.emulator, inversion.fixed_params),
        inversion=inversion,
        inversion_bands=inversion_bands,
        surface=Surface[config.surface.upper()],
    )
