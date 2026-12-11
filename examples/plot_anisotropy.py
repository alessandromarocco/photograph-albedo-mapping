"""
Anisotropy correction of glacier ice
====================================

Glacier ice does not reflect light equally in all directions: it scatters strongly
forward. A camera seeing the surface from one direction therefore measures a Lambertian
albedo that must be corrected to obtain the spectral albedo. This example shows the
correction term f̃ of Ren et al. (2021), ``alpha = alpha_Lamb - f̃``, as a function of the
viewing direction, and its map over the Zongo glacier tongue.

The polar diagrams need no data. The map requires the Zongo example dataset (DEM and VIS
camera installation).
"""

# %%
# Data location
# -------------
# Coefficients are generic data of ``pam`` (``pam.data``).
# The Zongo example dataset is the folder given by the ``PAM_ZONGO_DATA`` environment
# variable (by default ``pam_workspace/dataset`` next to the repository).
import os
from pathlib import Path

import pam.data

REPO_DIR = Path(pam.__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PAM_ZONGO_DATA", REPO_DIR.parent / "pam_workspace" / "dataset"))
SITE_DIR = DATA_DIR / "sites" / "zongo"

# %%
# The Ren et al. (2021) model
# ---------------------------
# Coefficients are tabulated per spectral band and surface type (scheme P2 for ice, P1 for
# snow). The VIS red channel (600 nm) uses the ice 520-600 nm band.
from pam.radiometry.anisotropy import Ren2021Model, Surface, load_ren2021_coefficients

coefficients = load_ren2021_coefficients(pam.data.path("anisotropy", "ren2021_coefficients.csv"))
model = Ren2021Model(coefficients)

print(coefficients[coefficients['surface'] == 'ice'][
    ['central_wavelength_nm', 'min_wavelength_nm', 'max_wavelength_nm', 'c1', 'c2', 'c3', 'theta_c']])

# %%
# Effect of the solar zenith angle on flat ice
# --------------------------------------------
# With the sun to the North (noon in the Southern Hemisphere), f̃ peaks in the forward
# scattering direction, to the South, and grows quickly with the solar zenith angle.
import matplotlib.pyplot as plt

from pam.visualization.anisotropy import plot_correction_polar

fig, axes = plt.subplots(1, 3, subplot_kw={'projection': 'polar'}, figsize=(15, 5))
for ax, sun_zenith in zip(axes, (15.0, 30.0, 60.0)):
    plot_correction_polar(model, 0.6, Surface.ICE, sun_zenith, ax=ax)
plt.tight_layout()
plt.show()

# %%
# Effect of the terrain orientation
# ---------------------------------
# A slope changes the local viewing and solar zenith angles (Ren et al. 2021, Eq. 3).
fig, axes = plt.subplots(1, 3, subplot_kw={'projection': 'polar'}, figsize=(15, 5))
for ax, aspect in zip(axes, (0.0, 90.0, 180.0)):
    plot_correction_polar(model, 0.6, Surface.ICE, 30.0, slope_deg=20.0, aspect_deg=aspect, ax=ax)
plt.tight_layout()
plt.show()

# %%
# Map over the glacier at the winter solstice
# -------------------------------------------
# At solar noon of the austral winter solstice (solar zenith ≈ 40°), the correction seen by
# the VIS camera varies strongly with the local topography.
from datetime import datetime, timezone

import numpy as np

from pam.config.settings import CameraConfig
from pam.core.camera import Camera
from pam.core.raster import DEM
from pam.geometry.angles import compute_viewing_angles
from pam.geometry.solar import solar_position
from pam.geometry.topography import compute_slope_aspect
from pam.radiometry.anisotropy import make_observation_geometry
from pam.visualization.terrain import plot_raster

dem = DEM.load_tiff(str(SITE_DIR / "dem.tif"))
camera = Camera(CameraConfig.from_yaml(SITE_DIR / "installations" / "vis_2023.yaml"))

x_center, y_center = dem.get_center_coordinates()
lon, lat = dem.convert_coordinates_to_lon_lat(x_center, y_center)
sun = solar_position(datetime(2023, 6, 21, 16, 34, tzinfo=timezone.utc), lat, lon)
print(f"Sun: zenith {sun.zenith:.2f}°, azimuth {sun.azimuth:.2f}°")

view_azimuth, view_zenith = compute_viewing_angles(dem, camera)
slope, aspect = compute_slope_aspect(dem)
geometry = make_observation_geometry(view_zenith, view_azimuth, sun, slope, aspect)

f_tilde = model.correction_term(0.6, geometry, surface=np.full(dem.data.shape, Surface.ICE))
plot_raster(dem.new_from_known(f_tilde), title="Anisotropy correction f̃ at 600 nm (ice)",
            camera_coords=camera.coords, vmin=0.0, vmax=0.3)
