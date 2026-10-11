"""
Topography computation module for DEM using RVT library

"""
# Third-party library imports
import rvt.vis

def compute_slope_aspect(dem):
    """
    Computes slope and aspect arrays from a DEM object.

    Args:
        dem (DEM): Digital Elevation Model object.
    
    Returns:
        tuple: (slope_array, aspect_array)
    """
    results = rvt.vis.slope_aspect(dem=dem.data, resolution_x=dem.dl, resolution_y=dem.dl)
    return results['slope'], results['aspect']

def compute_sky_view(dem):
    """
    Computes the Sky View Factor (SVF) array from a DEM object.

    Args:
        dem (DEM): Digital Elevation Model object.
    """
    results = rvt.vis.sky_view_factor(dem=dem.data, resolution=dem.dl)
    return results['svf']

def compute_hill_shade(dem, sun_azi, sun_elev):
    """
    Computes the hillshade array from a DEM object given solar geometry.

    Args:
        dem (DEM): Digital Elevation Model object.
        sun_azi (int or float): Solar azimuth angle (clockwise from North) in degrees.
        sun_eleve (int or float): Solar vertical angle (above the horizon) in degrees.
    """
    results = rvt.vis.hillshade(
        dem=dem.data, 
        resolution_x=dem.dl, 
        resolution_y=dem.dl, 
        sun_azimuth=sun_azi, 
        sun_elevation=sun_elev
    )
    return results

# The outputs could be in Raster objects. If someone needs to save
# them using Raster functions, you can do so with for example:
# slope, aspect = compute_slope_aspect(dem)
# dem.new_from_known(slope).save_tiff("output_slope.tif")