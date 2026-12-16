"""
Viewshed computation module using GDAL library
"""
# Third-party library imports
from osgeo import gdal

# Local application imports
from pam.core.raster import Raster

gdal.UseExceptions()

def compute_viewshed(dem, cam, height=None):
    """
    Computes the viewshed for a given DEM and Camera.

    The viewshed is computed in memory: nothing is written next to the DEM, whose folder may
    be read-only (shared or downloaded dataset).

    Args:
        dem (DEM): Digital Elevation Model object.
        cam (Camera): Camera object
        height (float): Height above ground to compute viewshed (optional)
    """
    src_ds = gdal.Open(dem.filepath)
    
    # Compute the height above if not given
    if not height:
        gt = src_ds.GetGeoTransform()

        gt_inv = gdal.InvGeoTransform(gt) # invert for map -> pixel
        px, py = gdal.ApplyGeoTransform(gt_inv, cam.coords[0], cam.coords[1])

        # It will return fractional pixel coordinates, so convert to int
        # before using them to read. Round to nearest with +0.5
        py = int(py + 0.5)
        px = int(px + 0.5)

        # Read pixel data
        obs_dem_z = float(src_ds.ReadAsArray(px, py, 1, 1)[0, 0])

        height = max(cam.coords[2] - obs_dem_z, 2)
    
    ds = gdal.ViewshedGenerate(
            src_ds.GetRasterBand(1),
            "MEM",
            "",
            [],
            cam.coords[0],
            cam.coords[1],
            height,
            0,  # target height
            1,  # visible value
            0,  # invisible value
            0,  # out of range value
            0,  # no data value,
            0.85714,  # df curv coeff
            gdal.GVM_Edge,
            0,  # max distance
            heightMode=gdal.GVOT_NORMAL,
            options=["UNUSED=YES"],
        )
    
    # Return a new Raster object representing the viewshed
    viewshed_data = ds.GetRasterBand(1).ReadAsArray()

    ds = None

    return Raster(viewshed_data, dem.cols, dem.rows, dem.xmin, dem.ymin, dem.dl, dem.crs)