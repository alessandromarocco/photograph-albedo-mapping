"""
Geometry module for calculating viewing and solar angles.
"""

import numpy as np
import pyproj


def local_zenith_cosine(slope, aspect, zenith, azimuth):
    """
    Cosine of a zenith angle measured from the local surface normal instead of the vertical.

    cos(theta_local) = cos(a) cos(theta) + sin(a) sin(theta) cos(b - phi)

    Same rotation for the sun (illumination angle, report Eq. 4.6; Ren et al. 2021 Eq. 3b)
    and for the camera (Ren et al. 2021 Eq. 3a). All angles in radians; inputs broadcast.

    Args:
        slope (array-like): Terrain slope a.
        aspect (array-like): Terrain aspect b, clockwise from North.
        zenith (array-like): Zenith angle theta of the direction (sun or camera).
        azimuth (array-like): Azimuth phi of the direction, clockwise from North.

    Returns:
        numpy.ndarray: cos(theta_local), not clipped (negative when the direction is below
                       the local horizon).
    """
    return (np.cos(slope) * np.cos(zenith)
            + np.sin(slope) * np.sin(zenith) * np.cos(aspect - azimuth))


def compute_viewing_angles(dem, cam):
    """
    Computes Viewing Azimuth Angle (VAA) and Viewing Zenith Angle (VZA) 
    for an entire DEM relative to a specific Camera's position.
    
    Args:
        dem (DEM): The digital elevation model object.
        cam (Camera): The camera object containing spatial coordinates.
        
    Returns:
        tuple: (vaa_map, vza_map) as 2D numpy arrays in degrees.
    """
    ny, nx = dem.data.shape
    
    # Generate 2D grids of the projected coordinates (in meters)
    x_coords_proj = dem.xmin + np.arange(nx) * dem.dl
    y_coords_proj = dem.ymin + np.arange(ny)[::-1] * dem.dl
    x_grid_proj, y_grid_proj = np.meshgrid(x_coords_proj, y_coords_proj)
    
    # Transform Projected (X, Y) to Geodetic (Lon, Lat)
    proj_to_geo = pyproj.Transformer.from_crs(dem.crs, "EPSG:4326", always_xy=True)
    lon_p, lat_p = proj_to_geo.transform(x_grid_proj, y_grid_proj)
    
    # Transform Geodetic to ECEF for the DEM
    geo_to_ecef = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:4978", always_xy=True)
    x_p, y_p, z_p = geo_to_ecef.transform(lon_p, lat_p, dem.data)
    
    # Extract and convert Camera coordinates to Geodetic, then to ECEF
    lon_c, lat_c = dem.convert_coordinates_to_lon_lat(cam.coords[0], cam.coords[1])
    alt_c = cam.coords[2]
    x_c, y_c, z_c = geo_to_ecef.transform(lon_c, lat_c, alt_c)
    
    # Compute vector components in ECEF
    dx = x_c - x_p
    dy = y_c - y_p
    dz = z_c - z_p
    
    # Convert ECEF to local ENU (expanded for 2D element-wise math)
    lat_rad = np.radians(lat_p)
    lon_rad = np.radians(lon_p)
    
    sin_lat = np.sin(lat_rad)
    cos_lat = np.cos(lat_rad)
    sin_lon = np.sin(lon_rad)
    cos_lon = np.cos(lon_rad)
    
    # ENU Matrix multiplication applied element-wise across the grids
    e = -sin_lon * dx + cos_lon * dy
    n = -sin_lat * cos_lon * dx - sin_lat * sin_lon * dy + cos_lat * dz
    u =  cos_lat * cos_lon * dx + cos_lat * sin_lon * dy + sin_lat * dz
    
    # Compute VAA and VZA natively on the 2D arrays
    vaa = np.degrees(np.arctan2(e, n))
    vaa = (vaa + 360) % 360  # Normalize to 0 - 360 degrees
    
    distance = np.sqrt(e**2 + n**2 + u**2)
    
    # Suppress warnings in case distance is 0 (camera is exactly ON a DEM pixel)
    with np.errstate(invalid='ignore', divide='ignore'):
        vza = np.degrees(np.arccos(u / distance))
        
    return vaa, vza