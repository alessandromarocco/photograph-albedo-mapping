"""
Terrain attributes from the DEM
===============================

Computes the slope, aspect and sky-view factor of the DEM. These attributes drive the
topographic correction of the incident irradiance (direct beam on a tilted surface and
obstruction of the diffuse sky radiation).

Requires the DEM of the Zongo example dataset.
"""

# %%
# Data location
# -------------
# The Zongo example dataset is the folder given by the ``PAM_ZONGO_DATA`` environment
# variable (by default ``pam_workspace/dataset`` next to the repository).
import os
from pathlib import Path

import pam

REPO_DIR = Path(pam.__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PAM_ZONGO_DATA", REPO_DIR.parent / "pam_workspace" / "dataset"))
SITE_DIR = DATA_DIR / "sites" / "zongo"

DEM_FILE = SITE_DIR / "dem.tif"

# %%
# DEM
# ---
from pam.core.raster import DEM
from pam.visualization.terrain import plot_dem

dem = DEM.load_tiff(str(DEM_FILE))
plot_dem(dem, contour=True)

# %%
# Slope and aspect
# ----------------
# Both are returned in radians; the aspect is a geographic azimuth (clockwise from North).
from pam.geometry.topography import compute_slope_aspect
from pam.visualization.terrain import plot_slope_aspect

slope, aspect = compute_slope_aspect(dem)
plot_slope_aspect(slope, aspect, dem=dem, in_degrees=True)

# %%
# Sky-view factor
# ---------------
# Fraction of the sky hemisphere visible from each cell (1 on a flat open surface). It
# scales the diffuse irradiance.
from pam.geometry.topography import compute_sky_view
from pam.visualization.terrain import plot_sky_view

sky_view = compute_sky_view(dem)
plot_sky_view(sky_view, dem=dem)
