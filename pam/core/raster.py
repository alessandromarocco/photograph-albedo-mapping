"""
Core raster data structures for Photograph Albedo Mapping (PAM).

This module contains the foundational spatial containers including the base 
Raster class, the DEM (Digital Elevation Model) class, and the ProjectedStack 
used for multi-band image processing.
"""

# Standard library imports
import warnings
from datetime import datetime

# Third-party library imports
import rasterio
from rasterio.transform import from_origin
import numpy as np
import pyproj

# Local application imports
from pam.io.exif import parse_exif_datetime
from pam.io.pairing import DEFAULT_PAIRING_TOLERANCE



class Raster:
    """
    Mother class for any georeferenced 2D grid
    """

    def __init__(self, data, cols, rows, xmin, ymin, dl, crs, filepath=None):
        self.data = data
        self.cols = cols
        self.rows = rows
        self.xmin = xmin
        self.ymin = ymin
        self.dl = dl
        self.crs = crs
        self.filepath = filepath 

    @classmethod
    def load_tiff(cls, filename):
        """
        Reads a GeoTIFF file format and initializes the Raster instance with the needed information
        """
        with rasterio.open(filename) as src:
            data = src.read(1) # first band of the file
            cols = src.width # width of the grid
            rows = src.height # height of the grid
            transform = src.transform
            
            xmin = transform[2]  # XMIN (West)
            ymin = transform[5] + (transform[4] * rows)  # YMIN (South)
            dl = transform[0]  # pixel size
            crs = src.crs

        return cls(data, cols, rows, xmin, ymin, dl, crs, filename)
    
    def new_from_known(self, data):
        """
        Creates a new Raster instance using the spatial metadata of the current one.
        """
        return Raster(data, self.cols, self.rows, self.xmin, self.ymin, self.dl, self.crs)


    def save_tiff(self, filename):
        """
        Save the data in a GeoTIFF format.
        """
        # Reconstruct the top-left Y coordinate (North bound)
        north = self.ymin + (self.rows * self.dl)
        
        # Use a context manager to ensure safe file closure
        with rasterio.open(
            filename, 'w', 
            driver='GTiff',
            height=self.rows, 
            width=self.cols,
            count=1, 
            dtype=self.data.dtype,  
            crs=self.crs,
            transform=from_origin(self.xmin, north, self.dl, self.dl) 
        ) as dest:
            dest.write(self.data, 1)



def polygon_mask(raster, polygons):
    """
    Cells of a raster grid inside polygons (e.g. a glacier outline).

    A cell belongs to the mask when its centre lies inside a polygon.

    Args:
        raster (Raster): Raster giving the grid (e.g. the DEM).
        polygons (str, Path or geopandas.GeoDataFrame): Vector file readable by geopandas
            (GeoPackage, shapefile...) or polygons already loaded. They are reprojected to
            the raster CRS when their CRS is known.

    Returns:
        numpy.ndarray: Boolean map (rows, cols), True inside the polygons.
    """
    import geopandas as gpd
    from rasterio.features import geometry_mask

    if not isinstance(polygons, gpd.GeoDataFrame):
        polygons = gpd.read_file(polygons)
    if polygons.crs is not None and raster.crs is not None:
        polygons = polygons.to_crs(raster.crs)

    north = raster.ymin + raster.rows * raster.dl
    return geometry_mask(polygons.geometry, out_shape=(raster.rows, raster.cols),
                         transform=from_origin(raster.xmin, north, raster.dl, raster.dl),
                         invert=True)


class DEM(Raster):
    """
    Core data structure representing a Digital Elevation Model.
    """
    
    def get_look_up_table(self, step_size=500):
        """Generates an array of altitude nodes based on the DEM's elevation range."""
        z_min = np.nanmin(self.data)
        z_max = np.nanmax(self.data)
        
        # Small buffer so interpolation doesn't fail at edges
        z_min = max(0, z_min - 10) 
        z_max = z_max + 10
        
        # Adaptive altitude nodes
        num_nodes = int(np.ceil((z_max - z_min) / step_size)) + 1
        num_nodes = max(num_nodes, 3) # Minimum 3 points for a curve
        
        return np.linspace(z_min, z_max, num_nodes)
    
    def get_center_coordinates(self):
        """Returns the (X, Y) coordinates of the center of the DEM."""
        half_width = (self.cols * self.dl) / 2
        half_height = (self.rows * self.dl) / 2
        
        center_x = self.xmin + half_width
        center_y = self.ymin + half_height

        return center_x, center_y 
    
    def convert_coordinates_to_lon_lat(self, X, Y):
        """Transforms projected X, Y coordinates to geographic Longitude, Latitude."""
        transformer = pyproj.Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)
        lon, lat = transformer.transform(X, Y)
        return lon, lat
       
    def get_elevation_from_coordinates(self, X, Y): 
        """
        Return altitude from X and Y coordinates.
        Works for individual X, Y scalars and also for numpy arrays.
        """
        ymax = self.ymin + (self.rows * self.dl)

        col = (np.array(X) - self.xmin) / self.dl
        row = (ymax - np.array(Y)) / self.dl

        col = np.atleast_1d(np.round(col).astype(int))
        row = np.atleast_1d(np.round(row).astype(int))

        valid_mask = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)

        elevations = np.full(col.shape, np.nan)
        elevations[valid_mask] = self.data[row[valid_mask], col[valid_mask]]

        return elevations if elevations.size > 1 else elevations[0]
    
    def coordinates_to_indices(self, X, Y):
        """
        Convert (X, Y) coordinates into matrix indices (row, col).
        Supports scalars and NumPy arrays.
        """
        ymax = self.ymin + (self.rows * self.dl)

        col = (np.array(X) - self.xmin) / self.dl
        row = (ymax - np.array(Y)) / self.dl

        row_idx = np.round(row).astype(int)
        col_idx = np.round(col).astype(int)

        return row_idx, col_idx
    

class ProjectedChannel(Raster):
    """
    Represents a single projected band with spectral metadata.
    """

    def __init__(self, data, raster_metadata, wavelength=None, channel_name=None, timestamp=None):
        super().__init__(data, raster_metadata.cols, raster_metadata.rows, 
                         raster_metadata.xmin, raster_metadata.ymin, 
                         raster_metadata.dl, raster_metadata.crs)
        self.wavelength = wavelength
        self.channel_name = channel_name
        self.timestamp = timestamp

    def set_data(self, new_data):
        self.data = new_data



def _timestamps_match(ts_a, ts_b, tolerance):
    """
    Checks whether two capture times differ by at most `tolerance`.

    Timestamps are datetimes or EXIF strings ('YYYY:MM:DD HH:MM:SS'). Timestamps that
    cannot be compared as times (missing, unparseable, naive vs aware) only match if equal.
    """
    if ts_a == ts_b:
        return True
    try:
        dt_a, dt_b = (
            ts if isinstance(ts, datetime) else parse_exif_datetime(str(ts))
            for ts in (ts_a, ts_b)
        )
        return abs(dt_a - dt_b) <= tolerance
    except (ValueError, TypeError):
        return False


class ProjectedStack(Raster):
    """The final multi-band container initialized from a base Raster or DEM."""

    def __init__(self, base_raster, time_tolerance=DEFAULT_PAIRING_TOLERANCE):
        """
        Args:
            base_raster (Raster): Raster (usually the DEM) giving the spatial grid.
            time_tolerance (timedelta): Maximum capture time difference between channels
                                        added to the stack (VIS and NIR cameras are not
                                        triggered at the exact same time).
        """
        # Initialize the parent Raster with the spatial properties of the base_raster
        super().__init__(None, base_raster.cols, base_raster.rows,
                         base_raster.xmin, base_raster.ymin,
                         base_raster.dl, base_raster.crs)
        self.channels = []
        self.wavelengths = []
        self.channel_names = []
        self.timestamp = None
        self.time_tolerance = time_tolerance

    def add_channels(self, new_channels: list): # Assumes list[ProjectedChannel]
        """Merge new channels, re-sort, and update metadata."""
        if not new_channels:
            return
            
        self.channels.extend(new_channels)
        
        # Sort by wavelength (handling None values safely)
        self.channels = sorted(self.channels, key=lambda x: (x.wavelength is None, x.wavelength))
        
        # Update the 3D data cube (Rows, Cols, Bands)
        self.data = np.stack([c.data for c in self.channels], axis=-1)
        
        # Synchronize metadata
        self.wavelengths = [c.wavelength for c in self.channels]
        self.channel_names = [c.channel_name for c in self.channels]
        
        # The stack keeps the timestamp of the first timestamped channels added
        new_timestamp = new_channels[0].timestamp
        if self.timestamp is None and new_timestamp:
            self.timestamp = new_timestamp
        elif not _timestamps_match(self.timestamp, new_timestamp, self.time_tolerance):
            warnings.warn(
                f"Channel capture times differ by more than {self.time_tolerance}: "
                f"{self.timestamp} and {new_timestamp}.",
                UserWarning,
            )

    def set_channel(self, new_data, wl):
        """Updates the data array for a specific wavelength."""
        ind_wl = self.wavelengths.index(wl)
        self.data[:, :, ind_wl] = new_data
        self.channels[ind_wl].set_data(new_data)

    def get_channel_data(self, wl):
        """Retrieves the 2D array for a specific wavelength."""
        return self.data[:, :, self.wavelengths.index(wl)]

    def get_rgb(self, r_idx=2, g_idx=1, b_idx=0):
        """
        Extracts three channels as an (rows, cols, 3) array ordered (red, green, blue).

        Channels are sorted by wavelength, so the defaults (2, 1, 0) give a true-colour
        composite of the first three channels. Values are not rescaled (sensor DN); use
        `pam.visualization.images.display_rgb` for display.
        """
        if len(self.channels) < 3:
            raise ValueError(f"Error: Stack only has {len(self.channels)} channels. Need at least 3 for RGB.")
        return self.data[:, :, [r_idx, g_idx, b_idx]].astype(float)

    def save_tiff(self, filename):
        """Overrides the mother class to save a multi-band GeoTIFF with metadata."""
        n_bands = self.data.shape[-1]

        # Metadata preparation
        meta_tags = {
            "CHANNEL_NAMES": ",".join(self.channel_names),
            "WAVELENGTHS": ",".join(map(str, self.wavelengths)),
            "TIMESTAMP": str(self.timestamp)
        }

        # Reconstruct the top-left Y coordinate (North bound)
        north = self.ymin + (self.rows * self.dl)

        with rasterio.open(
            filename, 'w', 
            driver='GTiff',
            height=self.rows, width=self.cols,
            count=n_bands, dtype=self.data.dtype,
            crs=self.crs,
            transform=from_origin(self.xmin, north, self.dl, self.dl),
        ) as dst:
            for i in range(n_bands):
                dst.write(self.data[:, :, i], i + 1)
            
            # Tags are written directly in the file
            dst.update_tags(**meta_tags)

    @classmethod
    def load_tiff(cls, filename):
        """Overrides the mother class to import a multi-band GeoTIFF and metadata."""
        with rasterio.open(filename) as src:
            # Retrieve tags
            tags = src.tags()
            names = tags.get("CHANNEL_NAMES", "").split(",")
            wls_str = tags.get("WAVELENGTHS", "").split(",")
            wls = [float(x) if x != "None" and x != "" else None for x in wls_str]
            ts = tags.get("TIMESTAMP", None)

            transform = src.transform
            cols, rows = src.width, src.height
            xmin = transform[2]
            ymin = transform[5] + (transform[4] * rows)
            dl = transform[0]
            crs = src.crs
            
            # Gnerate a Raster and pass it to cls() to initialize the ProjectedStack
            base_raster = Raster(None, cols, rows, xmin, ymin, dl, crs)
            instance = cls(base_raster)
            instance.timestamp = ts
            
            # Data loading and reconstruction
            raw_data = src.read()
            instance.data = np.moveaxis(raw_data, 0, -1)
            
            for i in range(src.count):
                ch_name = names[i] if i < len(names) else f"band_{i+1}"
                ch_wl = wls[i] if i < len(wls) else None
                
                # Assumes ProjectedChannel is also imported in this file
                new_ch = ProjectedChannel(instance.data[:, :, i], base_raster, 
                                          wavelength=ch_wl, channel_name=ch_name, 
                                          timestamp=ts)
                instance.channels.append(new_ch)
            
            instance.channel_names = [c.channel_name for c in instance.channels]
            instance.wavelengths = [c.wavelength for c in instance.channels]
            
            return instance