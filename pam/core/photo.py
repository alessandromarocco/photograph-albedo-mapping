"""
Core photo data structure for Photograph Albedo Mapping (PAM).

This module contains the Photo class, which handles the ingestion of RAW
and TIFF image files, metadata extraction (timestamps), and multi-spectral
channel management. RAW files are read as linear Bayer sensor values (black level
subtracted, bilinear demosaicing, no colour processing).
"""
# Third-party library imports
import numpy as np
import exifread
import rawpy
import tifffile
from scipy.ndimage import convolve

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
        # RAW only: detected clipping levels per Bayer colour (see read_bayer_raw)
        self.clipping_levels = None

    @classmethod
    def from_raw(cls, raw_path, timestamp=None, spectral_channels=None):
        """
        Import a RAW file as linear sensor values, in (H, W, C) format.

        No colour processing is applied (no white balance, colour matrix or gamma): the
        values are the Bayer photosite digital numbers minus the black level, in sensor
        units (`read_bayer_raw`). Without `spectral_channels`, channels are (red, green,
        blue). With band configurations, channel i is read from the Bayer pixel given by
        the `raw_channel` of the i-th band, whatever the order of the bands.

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

        data, levels = read_bayer_raw(raw_path, return_levels=True)
        if order is not None:
            data = data[:, :, order]
        photo = cls(data, timestamp, spectral_channels)
        photo.clipping_levels = levels
        return photo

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

# Bilinear interpolation kernel: same-colour neighbours at distance 1 (weight 2) and on the
# diagonals (weight 1); used as a normalized convolution on each colour plane.
_BILINEAR_KERNEL = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32)


def demosaic_bilinear(mosaic, colors, saturated=None):
    """
    Bilinear demosaicing of a Bayer mosaic, keeping linear sensor values.

    Each output channel keeps the measured value at the photosites of its colour and is
    the mean of the nearest same-colour photosites elsewhere (2 or 4 neighbours). Values
    are not mixed between colours.

    Args:
        mosaic (numpy.ndarray): (H, W) photosite values (black level subtracted).
        colors (numpy.ndarray): (H, W) colour index of each photosite: 0 red, 1 green,
                                2 blue (a second green may be given as 3).
        saturated (numpy.ndarray, optional): (H, W) boolean mask of saturated photosites.
                                             Output values using one of them are NaN.

    Returns:
        numpy.ndarray: (H, W, 3) float32 array, channels (red, green, blue).
    """
    colors = np.where(colors == 3, 1, colors)
    mosaic = mosaic.astype(np.float32)
    if saturated is None:
        saturated = np.zeros(mosaic.shape, dtype=bool)

    channels = []
    for c in range(3):
        plane = colors == c
        valid = (plane & ~saturated).astype(np.float32)
        weights = convolve(valid, _BILINEAR_KERNEL, mode='mirror')
        values = convolve(mosaic * valid, _BILINEAR_KERNEL, mode='mirror')
        with np.errstate(divide='ignore', invalid='ignore'):
            channel = values / weights
        # Measured photosites keep their own value
        channel[plane] = mosaic[plane]
        touched = convolve((plane & saturated).astype(np.float32), _BILINEAR_KERNEL, mode='mirror')
        channel[(touched > 0) & ~(plane & ~saturated)] = np.nan
        channel[plane & saturated] = np.nan
        channels.append(channel)
    return np.stack(channels, axis=-1)


def apply_raw_flip(data, flip):
    """
    Orients an image as the camera did (LibRaw `sizes.flip`).

    Args:
        data (numpy.ndarray): (H, W, ...) array in sensor orientation.
        flip (int): 0 none, 3 rotation by 180°, 5 by 90° counterclockwise, 6 by 90° clockwise.

    Returns:
        numpy.ndarray: The oriented array.
    """
    rotations = {0: 0, 3: 2, 5: 1, 6: -1}
    if flip not in rotations:
        raise ValueError(f"Unsupported RAW flip code {flip}.")
    return np.rot90(data, k=rotations[flip], axes=(0, 1))


def _pile_up(values, extreme, toward, tolerance, min_count, contrast, width):
    """Whether photosites pile up at an extreme value (clipping), see `clipping_levels`."""
    distance = toward * (extreme - values)            # >= 0, inward from the extreme
    at_extreme = np.count_nonzero(distance <= tolerance)
    inside = np.count_nonzero((distance > tolerance) & (distance <= tolerance + width))
    expected = inside / width * (tolerance + 1)        # same density as just inside
    return at_extreme >= min_count and at_extreme >= contrast * max(expected, 1.0)


def clipping_levels(mosaic, colors, tolerance=1, min_count=4, contrast=4, width=64):
    """
    Detects the raw levels where the sensor clipped, per colour of the filter array.

    Clipped photosites pile up at one value (within a DN). That value depends on the camera
    AND the ISO: e.g. the Canon EOS 5D Mark II clips at 15 760 at full ISOs but at 12 810 at
    ISO 160/320/640, the EOS 400D at 3 726 at ISO 100 and 4 057 above, whatever the LibRaw
    `white_level` and the bit depth. It is therefore read in each image: a pile-up at the
    highest (or lowest) value of a colour, denser than the values just inside. Without
    pile-up, or for a uniform colour, nothing is considered clipped at that end.

    Args:
        mosaic (numpy.ndarray): (H, W) raw values (before black subtraction).
        colors (numpy.ndarray): (H, W) colour index of each photosite.
        tolerance (int): The pile-up spans the extreme value and the `tolerance` next ones.
        min_count (int): Minimum number of photosites in the pile-up.
        contrast (float): Minimum ratio between the pile-up and the count expected from the
                          density of the `width` DN just inside.
        width (int): Width (DN) of the reference interval.

    Returns:
        dict: Colour index -> (low, high) clipping levels (raw DN, NaN when nothing
              clipped at that end).
    """
    levels = {}
    for color in np.unique(colors):
        values = mosaic[colors == color]
        low, high = float(values.min()), float(values.max())
        if high - low <= tolerance:   # uniform colour (synthetic data): nothing to compare
            levels[int(color)] = (np.nan, np.nan)
            continue
        levels[int(color)] = (
            low if _pile_up(values, low, -1, tolerance, min_count, contrast, width) else np.nan,
            high if _pile_up(values, high, 1, tolerance, min_count, contrast, width) else np.nan,
        )
    return levels


def clipped_photosites(mosaic, colors, levels, tolerance=1):
    """Boolean mask of the photosites at a clipping level (see `clipping_levels`)."""
    clipped = np.zeros(mosaic.shape, dtype=bool)
    for color, (low, high) in levels.items():
        here = colors == color
        if np.isfinite(high):
            clipped |= here & (mosaic >= high - tolerance)
        if np.isfinite(low):
            clipped |= here & (mosaic <= low + tolerance)
    return clipped


def read_bayer_raw(raw_path, return_levels=False):
    """
    Reads the linear Bayer values of a RAW file, demosaiced at full resolution.

    Photosite values minus the per-channel black level, in sensor digital numbers (e.g.
    0 to ~14 700 for a 14-bit Canon EOS 5D Mark II, ~3 800 for a 12-bit EOS 400D). Clipped
    photosites (saturated, or at the bottom of the range) are detected in the image itself
    (`clipping_levels`) and make the values that use them NaN. The image is oriented as the
    camera did.

    Args:
        raw_path (str): RAW file.
        return_levels (bool): Also return the detected clipping levels.

    Returns:
        numpy.ndarray: (H, W, 3) float32 array, channels (red, green, blue); with
                       `return_levels`, a tuple (array, levels), levels as returned by
                       `clipping_levels` (raw DN, before black subtraction).
    """
    with rawpy.imread(raw_path) as raw:
        mosaic = raw.raw_image_visible.astype(np.float32)
        colors = raw.raw_colors_visible.copy()
        black = np.asarray(raw.black_level_per_channel, dtype=np.float32)
        flip = raw.sizes.flip
        color_desc = raw.color_desc.decode()

    if color_desc[:3] != "RGB":
        raise ValueError(f"Unsupported colour filter array {color_desc!r}.")
    levels = clipping_levels(mosaic, colors)
    clipped = clipped_photosites(mosaic, colors, levels)
    data = apply_raw_flip(demosaic_bilinear(mosaic - black[colors], colors, clipped), flip)
    return (data, levels) if return_levels else data
