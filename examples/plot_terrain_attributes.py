"""
Terrain attributes from the DEM
===============================

Computes the slope, aspect and sky-view factor of the DEM. These attributes drive the
topographic correction of the incident irradiance (direct beam on a tilted surface and
obstruction of the diffuse sky radiation).

Requires the site DEM in the workspace folder: ``input/dem.tif``.
"""

# %%
# Data location
# -------------
# Site data come from a ``pam_workspace`` folder next to the repository, or from the
# ``PAM_WORKSPACE`` environment variable.
import os
from pathlib import Path

import pam

REPO_DIR = Path(pam.__file__).resolve().parents[1]
WORKSPACE_DIR = Path(os.environ.get("PAM_WORKSPACE", REPO_DIR.parent / "pam_workspace"))

DEM_FILE = WORKSPACE_DIR / "input" / "dem.tif"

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
