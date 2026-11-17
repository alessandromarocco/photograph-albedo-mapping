"""
Georeferencing a pair of photographs
====================================

Projects the DEM into a VIS and a NIR photograph (monoplotting, Corripio 2004), then
projects the photographs back onto the DEM grid to build a georeferenced multi-band stack.

Requires the site data in the workspace folder: ``input/dem.tif`` and the RAW
photographs ``input/raw_photos/VIS/IMG_1923.CR2`` and ``input/raw_photos/NIR/IMG_2998.CR2``.
"""

# %%
# Data location
# -------------
# Camera configurations come from the repository's ``data/`` folder. Site data come from
# a ``pam_workspace`` folder next to the repository, or from the ``PAM_WORKSPACE``
# environment variable.
import os
from pathlib import Path

import pam

REPO_DIR = Path(pam.__file__).resolve().parents[1]
WORKSPACE_DIR = Path(os.environ.get("PAM_WORKSPACE", REPO_DIR.parent / "pam_workspace"))

DEM_FILE = WORKSPACE_DIR / "input" / "dem.tif"
VIS_RAW_FILE = WORKSPACE_DIR / "input" / "raw_photos" / "VIS" / "IMG_1923.CR2"
NIR_RAW_FILE = WORKSPACE_DIR / "input" / "raw_photos" / "NIR" / "IMG_2998.CR2"

# %%
# Camera configurations and DEM
# -----------------------------
# Each configuration holds the camera pose (position, target, roll), the sensor geometry
# and the spectral bands.
from pam.config.settings import CameraConfig
from pam.core.raster import DEM
from pam.visualization.terrain import plot_dem

config_vis = CameraConfig.from_yaml(REPO_DIR / "data" / "camsettings_vis.yaml")
config_nir = CameraConfig.from_yaml(REPO_DIR / "data" / "camsettings_nir.yaml")

dem = DEM.load_tiff(str(DEM_FILE))
plot_dem(dem, contour=True)

# %%
# Viewsheds
# ---------
# Only the DEM cells visible from the camera are projected. The viewshed is computed with
# GDAL from the camera position (it is written next to the DEM file).
from pam.core.camera import Camera
from pam.geometry.viewshed import compute_viewshed
from pam.visualization.terrain import plot_viewshed

cam_vis = Camera(config_vis)
cam_vis.set_vsh(compute_viewshed(dem, cam_vis))
plot_viewshed(cam_vis, dem=dem)

cam_nir = Camera(config_nir)
cam_nir.set_vsh(compute_viewshed(dem, cam_nir))

# %%
# Photographs
# -----------
# RAW files are read as linear Bayer sensor values (black level subtracted, bilinear
# demosaicing, no white balance, colour matrix or gamma), so that pixel values stay
# proportional to the radiance. Each band is read from its Bayer pixel (``raw_channel``).
# The capture time is read from the EXIF metadata. Displays stretch each channel
# separately and apply a display gamma (``balance=False`` keeps the relative channel
# levels); the data are not modified.
from pam.core.photo import Photo
from pam.visualization.images import plot_photo_channels, plot_photo_rgb

photo_vis = Photo.from_raw(str(VIS_RAW_FILE), spectral_channels=config_vis.bands)
photo_nir = Photo.from_raw(str(NIR_RAW_FILE), spectral_channels=config_nir.bands)

plot_photo_rgb(photo_vis, title="VIS image")
plot_photo_channels(photo_nir)

# %%
# Projecting the DEM into the photographs
# ---------------------------------------
# The projected DEM cells (cyan) must follow the topography visible in the photographs:
# this is the visual check of the camera pose.
from pam.geometry.projection import Projector

proj_vis = Projector(cam_vis, photo_vis, dem)
proj_vis.dem_projection()

proj_nir = Projector(cam_nir, photo_nir, dem)
proj_nir.dem_projection()

plot_photo_rgb(photo_vis, title="VIS image", show_dem=True)
plot_photo_rgb(photo_nir, title="NIR image", show_dem=True)

# %%
# Georeferenced multi-band stack
# ------------------------------
# Each photograph is projected back onto the DEM grid. The six channels are stacked and
# sorted by wavelength in a :class:`~pam.core.raster.ProjectedStack`.
from pam.core.raster import ProjectedStack
from pam.visualization.images import plot_stack, plot_stack_rgb

stack = ProjectedStack(dem)
stack.add_channels(proj_vis.img_projection())
stack.add_channels(proj_nir.img_projection())

print(f"Spectral bands: {stack.channel_names}")
print(f"Wavelengths (µm): {stack.wavelengths}")

plot_stack(stack)
plot_stack_rgb(stack, 2, 1, 0)  # VIS bands (red, green, blue)
plot_stack_rgb(stack, 5, 4, 3)  # NIR bands (nir_red, nir_green, nir_blue)

# %%
# The stack can be saved as a multi-band GeoTIFF keeping band names, wavelengths and
# capture time, e.g. ``stack.save_tiff("projected_channels.tif")``.
