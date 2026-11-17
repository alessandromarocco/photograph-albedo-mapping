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


def georeference_photos(context, raw_files):
    """
    Projects simultaneous photographs onto the DEM grid.

    Args:
        context (SiteContext): Site context (DEM and cameras with their viewsheds).
        raw_files (dict): Camera name (e.g. 'vis', 'nir') -> RAW file path.

    Returns:
        ProjectedStack: Channels of all photographs on the DEM grid. Cells outside the
                        camera views are 0.
    """
    stack = ProjectedStack(context.dem)

    for name, raw_file in raw_files.items():
        camera_context = context.cameras[name]
        photo = Photo.from_raw(str(raw_file), spectral_channels=camera_context.config.bands)

        projector = Projector(camera_context.camera, photo, context.dem)
        projector.dem_projection()
        stack.add_channels(projector.img_projection())

    return stack
