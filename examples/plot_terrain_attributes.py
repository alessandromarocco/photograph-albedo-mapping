import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pam.core.raster import DEM

from pam.geometry.topography import compute_slope_aspect
from pam.visualization.terrain import plot_dem, plot_slope_aspect

# Do the math
path = "/path/to/data" # path to external data
dem_path = path + "/input/dem.tif"

dem_path = "/path/to/data"

dem = DEM.load_tiff(dem_path)
slope, aspect = compute_slope_aspect(dem)

# Visualize the results
plot_dem(dem, contour=True)
plot_slope_aspect(slope, aspect)