"""
Visualization tools for terrain properties. 
"""

import numpy as np
import matplotlib.pyplot as plt
from cmcrameri import cm
import geopandas as gpd
import rasterio.features
from rasterio.transform import from_bounds

# ==========================================
# INTERNAL HELPER FUNCTIONS
# ==========================================

def _get_extent(dem):
    """Calculates the geographic bounding box from a DEM object."""
    if dem is None:
        return None
    xmax = dem.xmin + (dem.cols * dem.dl)
    ymax = dem.ymin + (dem.rows * dem.dl)
    return [dem.xmin, xmax, dem.ymin, ymax]

def _overlay_shapefile(ax, shapefile_path, has_extent=True, color='none', edgecolor='red', linewidth=1.5):
    """
    Helper to load and overlay a shapefile onto an existing matplotlib axis.
    """
    if shapefile_path is None:
        return
        
    if not has_extent:
        print("Warning: Overlaying a shapefile without a provided DEM. " 
              "The geographic coordinates will not align with the pixel indices!")
              
    try:
        gdf = gpd.read_file(shapefile_path)
        # Plot directly onto the provided axis
        gdf.plot(ax=ax, facecolor=color, edgecolor=edgecolor, linewidth=linewidth)
    except Exception as e:
        print(f"Failed to overlay shapefile: {e}")

# ==========================================
# PLOTTING FUNCTIONS
# ==========================================

def plot_raster(raster, title="Raster Data", cmap=cm.batlow, 
                dem_for_contours=None, camera_coords=None, 
                shapefile_path=None, clip_to_shapefile=False, 
                save_path=None, **kwargs):
    """
    A generic function to plot any Raster object with rich spatial overlays.
    
    Args:
        raster (Raster): The base pam.core.Raster object to plot.
        title (str): The customizable title of the plot.
        cmap (str or Colormap): The colormap to use (default: cm.batlow).
        dem_for_contours (Raster, optional): A DEM Raster object to overlay elevation contours.
        camera_coords (tuple, optional): An (Easting, Northing) tuple to plot the camera location.
        shapefile_path (str, optional): Path to a shapefile (e.g., glacier outline) to overlay.
        clip_to_shapefile (bool): If True and shapefile is provided, hides raster data outside the shape.
        save_path (str, optional): Path to save the resulting image.
        **kwargs: Additional keyword arguments passed to `plt.imshow` (e.g., vmin, vmax).
    """
    plt.figure(figsize=(15, 10))
    ax = plt.gca()
    
    # Standardize geographic coordinates for the base raster
    extent = _get_extent(raster)

    # Create a copy of the data so we don't accidentally delete the original raster data
    plot_data = raster.data.astype(float).copy() 
    
    if clip_to_shapefile and shapefile_path is not None:
        try:
            # Load the shapefile
            gdf = gpd.read_file(shapefile_path)
            
            # Create an Affine Transform so Python knows exactly where the pixels are in the real world
            xmax = raster.xmin + (raster.cols * raster.dl)
            ymax = raster.ymin + (raster.rows * raster.dl)
            transform = from_bounds(raster.xmin, raster.ymin, xmax, ymax, raster.cols, raster.rows)
            
            # Generate a boolean mask (True for pixels OUTSIDE the shapefile geometry)
            mask = rasterio.features.geometry_mask(
                geometries=gdf.geometry,
                out_shape=(raster.rows, raster.cols),
                transform=transform,
                invert=False 
            )
            
            # Apply the mask: set everything outside the shapefile to Not-a-Number (transparent)
            plot_data[mask] = np.nan
            
        except Exception as e:
            print(f"Warning: Failed to clip raster to shapefile: {e}")
    # ------------------------

    # 1. Plot the base 2D raster array (using our potentially clipped plot_data)
    im = ax.imshow(plot_data, cmap=cmap, extent=extent, origin='upper', **kwargs)
    plt.colorbar(im, ax=ax, label="Value")
    
    # Apply standard spatial labels
    ax.set_xlabel(f"Easting (m) - CRS: {raster.crs}", fontsize=12)
    ax.set_ylabel("Northing (m)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # 2. Overlay DEM/MTN Contours
    if dem_for_contours is not None:
        dem_extent = _get_extent(dem_for_contours)
        z_min = np.nanmin(dem_for_contours.data)
        z_max = np.nanmax(dem_for_contours.data)
        
        levels_major = np.arange(np.floor(z_min/100)*100, np.ceil(z_max/100)*100, 100)
        c = ax.contour(dem_for_contours.data, colors='black', levels=levels_major, 
                       alpha=0.5, extent=dem_extent, origin='upper', linewidths=1.0)
        ax.clabel(c, inline=True, fontsize=9, fmt='%1.0f m')

    # 3. Overlay Shapefile Outline (Glacier boundary)
    _overlay_shapefile(ax, shapefile_path, has_extent=(raster is not None))

    # 4. Overlay Camera Location
    if camera_coords is not None:
        ax.plot(camera_coords[0], camera_coords[1], marker='^', color='red', 
                markersize=10, markeredgecolor='black', label="Camera Location")
        ax.legend(loc='upper right', framealpha=0.9)

    ax.grid(True, linestyle='--', alpha=0.3)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

def plot_dem(dem, contour=False, shapefile_path=None, save_path=None):
    """
    Plots the DEM elevation data with CRS coordinates on the axes.
    Requires a pam.core.Raster or DEM object.
    """
    plt.figure(figsize=(15, 10))
    ax = plt.gca()
    
    extent = _get_extent(dem)
    
    im = ax.imshow(dem.data, cmap=cm.grayC, extent=extent, origin='upper')
    plt.colorbar(im, label="Elevation (m)")
    
    ax.set_xlabel(f"Easting (m) - CRS: {dem.crs}", fontsize=12)
    ax.set_ylabel("Northing (m)", fontsize=12)
    ax.set_title("Digital Elevation Model", fontsize=14, fontweight='bold')
    
    if contour:
        z_min = np.nanmin(dem.data)
        z_max = np.nanmax(dem.data)
        
        levels_major = np.arange(np.floor(z_min/100)*100, np.ceil(z_max/100)*100, 100)
        c = ax.contour(dem.data, colors='#A0522D', levels=levels_major, 
                       alpha=0.8, extent=extent, origin='upper')
        ax.clabel(c)
        
        levels_minor = np.arange(np.floor(z_min/100)*100, np.ceil(z_max/100)*100, 20)
        levels_minor = [x for x in levels_minor if x % 100 != 0]
        if levels_minor:
            ax.contour(dem.data, colors='#A0522D', levels=levels_minor, 
                       linewidths=0.75, alpha=0.6, extent=extent, origin='upper')

    # Overlay shapefile if provided
    _overlay_shapefile(ax, shapefile_path)

    ax.grid(True, linestyle='--', alpha=0.3)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()

def plot_slope_aspect(slope, aspect, dem=None, in_degrees=False, shapefile_path=None):
    """
    Plots the computed slope and aspect numpy arrays side by side.
    Optionally accepts a DEM to map arrays to geographic coordinates.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 5))
    extent = _get_extent(dem)
    
    if in_degrees:
        plot_slope, plot_aspect = np.degrees(slope), np.degrees(aspect)
        slope_title, aspect_title = 'Slope (deg)', 'Aspect (azimuth, 0 or 360 for North)'
    else:
        plot_slope, plot_aspect = slope, aspect
        slope_title, aspect_title = 'Slope (rad)', 'Aspect (azimuth, 0 or 2pi for North)'
    
    im1 = ax1.imshow(plot_slope, cmap=cm.imola, extent=extent, origin='upper')
    fig.colorbar(im1, ax=ax1)
    ax1.set_title(slope_title)
    _overlay_shapefile(ax1, shapefile_path, has_extent=(dem is not None))
    
    im2 = ax2.imshow(plot_aspect, cmap=cm.vikO, extent=extent, origin='upper')
    fig.colorbar(im2, ax=ax2)
    ax2.set_title(aspect_title)
    _overlay_shapefile(ax2, shapefile_path, has_extent=(dem is not None))
    
    plt.show()

def plot_sky_view(sky_view, dem=None, shapefile_path=None):
    """Plots the Sky View Factor numpy array."""
    plt.figure(figsize=(10, 5))
    ax = plt.gca()
    extent = _get_extent(dem)
    
    im = ax.imshow(sky_view, cmap=cm.lajolla, extent=extent, origin='upper')
    plt.colorbar(im)
    ax.set_title("Sky View Factor (0 to 1)")
    
    _overlay_shapefile(ax, shapefile_path, has_extent=(dem is not None))
    plt.show()

def plot_hillshade(hillshade_data, dem=None, shapefile_path=None):
    """Plots the hillshade numpy array."""
    plt.figure(figsize=(10, 5))
    ax = plt.gca()
    extent = _get_extent(dem)
    
    im = ax.imshow(hillshade_data, cmap=cm.grayC, extent=extent, origin='upper')
    plt.colorbar(im)
    ax.set_title("Hillshade")
    
    _overlay_shapefile(ax, shapefile_path, has_extent=(dem is not None))
    plt.show()

def plot_viewshed(camera, dem=None, shapefile_path=None, save_path=None):
    """
    Visualizes the camera's viewshed in real geographic coordinates.
    """
    if camera.vis is None:
        print("Error: No viewshed has been set for this camera.")
        return

    plt.figure(figsize=(15, 10))
    ax = plt.gca()
    extent = _get_extent(dem)
    
    # Plot the viewshed base (grayscale mask)
    ax.imshow(camera.vis.data, cmap="Grays_r", extent=extent, origin='upper')

    # If DEM is provided, overlay contextual geographic markers using real coordinates
    if dem is not None:
        # Plot camera location directly using Easting/Northing!
        ax.plot(camera.coords[0], camera.coords[1], "ro", markersize=6, label="Camera Position")
        
        z_min, z_max = np.nanmin(dem.data), np.nanmax(dem.data)
        levels_major = np.arange(np.floor(z_min/100)*100, np.ceil(z_max/100)*100, 100)
        c = ax.contour(dem.data, colors='#A0522D', levels=levels_major, alpha=0.8, extent=extent, origin='upper')
        ax.clabel(c)
        
        levels_minor = np.arange(np.floor(z_min/100)*100, np.ceil(z_max/100)*100, 20)
        levels_minor = [x for x in levels_minor if x % 100 != 0]
        if levels_minor:
            ax.contour(dem.data, colors='#A0522D', levels=levels_minor, linewidths=0.75, alpha=0.6, extent=extent, origin='upper')
            
        ax.legend()

    _overlay_shapefile(ax, shapefile_path, has_extent=(dem is not None))

    ax.set_title("Camera Viewshed")
    
    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
    plt.show()
    