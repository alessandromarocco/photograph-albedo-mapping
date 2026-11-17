"""
Core photo data structure for Photograph Albedo Mapping (PAM).

This module contains the Photo class, which handles the ingestion of RAW 
and TIFF image files, metadata extraction (timestamps), and multi-spectral 
channel management.
"""
# Third-party library imports
import numpy as np
import exifread
import rawpy
import tifffile

# Local application imports
from pam.config.settings import RAW_CHANNELS

class Photo:
    """
    Represents an unprojected terrestrial photograph.
    
    Handles the initialization of image arrays strictly in the 
    (Height, Width, Channels) format and manages spectral metadata.
    """
    
    def __init__(self, data, timestamp=None, spectral_channels=None):
        """
        Initialize the Photo object.
        
        Args:
            data (np.ndarray): The image array.
            timestamp (str, optional): The capture time of the photo.
            spectral_channels (dict, optional): Mapping of channel names to wavelengths.
        """
        # 3D Normalization ensuring (H, W, C) format
        if data.ndim == 2:
            self.data = data[:, :, np.newaxis]
        elif data.ndim == 3:
            self.data = data
        else:
            raise ValueError("Unsupported data dimensions. Must be 2D or 3D.")

        self.timestamp = timestamp
        
        self.spectral_channels = {}
        if spectral_channels is not None:
            for name, properties in spectral_channels.items():
                # If 'properties' is a BandConfig object, it extracts the wavelength. 
                # If it is already a float, it just keeps the float.
                self.spectral_channels[name] = getattr(properties, 'wavelength', properties)
                

        self.dem_on_img = None

    @classmethod
    def from_raw(cls, raw_path, timestamp=None, spectral_channels=None):
        """
        Import a RAW file in (H, W, C) format.

        Without `spectral_channels`, channels are in demosaiced order (red, green, blue).
        With band configurations, channel i is read from the Bayer pixel given by the
        `raw_channel` of the i-th band, whatever the order of the bands.

        Args:
            raw_path (str): RAW file.
            timestamp (str, optional): Capture time; read from EXIF if not given.
            spectral_channels (dict, optional): Band name -> BandConfig (with raw_channel).

        Raises:
            ValueError: If a band configuration has no raw_channel.
        """
        order = None
        if spectral_channels:
            missing = [name for name, band in spectral_channels.items()
                       if getattr(band, 'raw_channel', None) is None]
            if missing:
                raise ValueError(f"Bands {missing} have no raw_channel: the Bayer pixel of each "
                                 "band must be given explicitly in the camera configuration.")
            order = [RAW_CHANNELS.index(band.raw_channel) for band in spectral_channels.values()]

        if timestamp is None:
            with open(raw_path, 'rb') as f:
                tags = exifread.process_file(f, stop_tag='EXIF DateTimeOriginal')
                tag_date = tags.get('EXIF DateTimeOriginal')
                timestamp = str(tag_date) if tag_date else None
                
                if timestamp is None:
                    print(f"Warning: Missing date and time metadata for {raw_path}.")

        with rawpy.imread(raw_path) as raw:
            # postprocess natively returns (H, W, 3)
            data = raw.postprocess(
                use_camera_wb=True, 
                no_auto_bright=True, 
                bright=1.0, 
                demosaic_algorithm=rawpy.DemosaicAlgorithm(10),
                output_bps=16
            )

        if order is not None:
            data = data[:, :, order]
        return cls(data, timestamp, spectral_channels)

    @classmethod
    def from_tiff(cls, file_paths, spectral_channels=None, timestamp=None):
        """
        Load one or multiple TIFF files into (H, W, C) format.
        
        Args:
            file_paths (str or list): Path to a single multi-band TIFF, or 
                                      a list of paths to single-band TIFFs.
        """
        if isinstance(file_paths, str):
            # Case 1: Single file (e.g., RGB)
            data = tifffile.imread(file_paths)
            if data.ndim == 2:
                data = data[:, :, np.newaxis]
            # If TIFF was stored in (C, H, W), move axes back to (H, W, C)
            elif data.ndim == 3 and data.shape[0] < data.shape[1] and data.shape[0] < data.shape[2]:
                data = np.moveaxis(data, 0, -1)
        else:
            # Case 2: List of single-channel files
            bands = [tifffile.imread(p) for p in file_paths]
            # Stack on the last axis to obtain (H, W, C)
            data = np.stack(bands, axis=-1)

        return cls(data, timestamp, spectral_channels)

    @property
    def channel_names(self):
        """
        Return channel names based on the spectral dictionary, 
        or generic indexing if no dictionary is provided.
        """
        if self.spectral_channels:
            return list(self.spectral_channels.keys())
        return [f"band_{i}" for i in range(self.data.shape[-1])]

    def get_channel(self, name_or_index):
        """
        Retrieve a specific channel's data and its corresponding wavelength.
        
        Args:
            name_or_index (str or int): The name or index of the channel.
            
        Returns:
            tuple: (2D_numpy_array, wavelength)
        """
        if isinstance(name_or_index, str):
            if self.spectral_channels and name_or_index in self.spectral_channels:
                idx = self.channel_names.index(name_or_index)
                return self.data[:, :, idx], self.spectral_channels[name_or_index]
            raise KeyError(f"Channel '{name_or_index}' unknown or spectral_channels not defined.")
        
        # Access by index
        return self.data[:, :, name_or_index], None
    
    def set_dem(self, dem_on_img):
        """
        Set the projected DEM mask onto the image.
        """
        self.dem_on_img = dem_on_img