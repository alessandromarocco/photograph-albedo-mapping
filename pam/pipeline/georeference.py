"""
Georeferencing of simultaneous photographs for Photograph Albedo Mapping (PAM).

Each RAW photograph is demosaiced, the DEM is projected into it (report §4.2) and its
channels are projected back onto the DEM grid. The channels of all cameras are gathered in
one multi-band ProjectedStack, sorted by wavelength.
"""

# Local application imports
from pam.core.photo import Photo
from pam.core.raster import ProjectedStack
from pam.geometry.projection import Projector
from pam.io.exif import read_camera_id, read_exposure_setting


def check_photo(raw_file, config):
    """
    Checks that a photograph was taken with the calibrated body and exposure setting.

    A calibration holds for one body at one setting: applied to another photograph, it gives
    wrong albedos without any other sign.

    Args:
        raw_file (str or Path): RAW file.
        config (CameraConfig): Camera configuration. What it does not give (`serial`,
            `exposure_setting`) is not checked.

    Raises:
        ValueError: If the EXIF differs from the configuration.
    """
    if config.serial is not None:
        serial = read_camera_id(raw_file)['serial']
        if serial != config.serial:
            raise ValueError(f"{raw_file}: taken with body {serial}, the '{config.camera_id}' "
                             f"configuration is for body {config.serial}.")
    if config.exposure_setting is not None:
        setting = read_exposure_setting(raw_file).text
        if setting != config.exposure_setting:
            raise ValueError(f"{raw_file}: taken at {setting}, the '{config.camera_id}' "
                             f"calibration is for {config.exposure_setting}.")


def georeference_photos(context, raw_files):
    """
    Projects simultaneous photographs onto the DEM grid.

    Args:
        context (SiteContext): Site context (DEM and cameras with their viewsheds).
        raw_files (dict): Camera name (e.g. 'vis', 'nir') -> RAW file path.

    Returns:
        ProjectedStack: Channels of all photographs on the DEM grid. Cells outside the
                        camera views are 0.

    Raises:
        ValueError: If a photograph does not match its camera configuration (`check_photo`).
    """
    stack = ProjectedStack(context.dem)

    for name, raw_file in raw_files.items():
        camera_context = context.cameras[name]
        check_photo(raw_file, camera_context.config)
        photo = Photo.from_raw(str(raw_file), spectral_channels=camera_context.config.bands)

        projector = Projector(camera_context.camera, photo, context.dem)
        projector.dem_projection()
        stack.add_channels(projector.img_projection())

    return stack
