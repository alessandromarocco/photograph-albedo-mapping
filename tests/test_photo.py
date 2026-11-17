"""
Unit and integration tests for pam.core.photo.

This test suite covers image dimension normalization, multi-channel metadata 
handling, TIFF file ingestion (single and multiple files), and verifies RAW 
ingestion logic using mocked dependencies.
"""

import os
import pytest
import numpy as np
import tifffile
from unittest.mock import patch, MagicMock

# Local application imports
from pam.core.photo import Photo


# ==============================================================================
# INITIALIZATION & DIMENSION TESTS
# ==============================================================================

def test_photo_initialization_dimensions():
    """Verify that 2D arrays are expanded to 3D (H, W, 1) and 3D arrays are kept as (H, W, C)."""
    # 2D case (e.g., a single grayscale image)
    data_2d = np.ones((10, 15))
    photo_2d = Photo(data_2d)
    assert photo_2d.data.shape == (10, 15, 1)

    # 3D case (e.g., an RGB image)
    data_3d = np.ones((10, 15, 3))
    photo_3d = Photo(data_3d)
    assert photo_3d.data.shape == (10, 15, 3)

    # 1D or 4D should raise a ValueError
    with pytest.raises(ValueError, match="Unsupported data dimensions"):
        Photo(np.ones((10,)))


def test_photo_set_dem():
    """Test assigning a projected DEM mask to the photo object."""
    photo = Photo(np.ones((10, 10, 3)))
    dem_mask = np.zeros((10, 10), dtype=np.uint8)
    
    photo.set_dem(dem_mask)
    assert hasattr(photo, 'dem_on_img')
    assert np.array_equal(photo.dem_on_img, dem_mask)


# ==============================================================================
# SPECTRAL METADATA TESTS
# ==============================================================================

def test_photo_channel_names():
    """Test channel name generation with and without a spectral dictionary."""
    # Without dictionary: Should generate generic names
    photo_generic = Photo(np.ones((10, 10, 3)))
    assert photo_generic.channel_names == ["band_0", "band_1", "band_2"]

    # With dictionary
    spec_dict = {"blue": 0.46, "green": 0.53, "red": 0.60}
    photo_spec = Photo(np.ones((10, 10, 3)), spectral_channels=spec_dict)
    assert photo_spec.channel_names == ["blue", "green", "red"]


def test_photo_get_channel():
    """Test retrieving channels by index and by name, and catching bad requests."""
    data = np.stack([
        np.ones((5, 5)) * 10,  # Band 0
        np.ones((5, 5)) * 20   # Band 1
    ], axis=-1)
    
    spec_dict = {"nir1": 0.81, "nir2": 0.90}
    photo = Photo(data, spectral_channels=spec_dict)

    # 1. Access by valid integer index
    arr_idx, wl_idx = photo.get_channel(0)
    assert np.all(arr_idx == 10)
    assert wl_idx is None  # Index access doesn't return wavelength mapped from dict

    # 2. Access by valid string name
    arr_name, wl_name = photo.get_channel("nir2")
    assert np.all(arr_name == 20)
    assert wl_name == 0.90

    # 3. Access by invalid string name
    with pytest.raises(KeyError, match="unknown or spectral_channels not defined"):
        photo.get_channel("swir")


# ==============================================================================
# TIFF INGESTION TESTS (Integration)
# ==============================================================================

def test_from_tiff_single_file(tmp_path):
    """Test loading a multi-band TIFF and enforcing (H, W, C) axes mapping."""
    test_file = tmp_path / "rgb_test.tif"
    
    # Simulate an image saved in (Channels, Height, Width) format
    dummy_data = np.random.randint(0, 255, (3, 10, 15), dtype=np.uint8)
    
    tifffile.imwrite(
        str(test_file), 
        dummy_data, 
        photometric='rgb', 
        planarconfig='separate'
    )
    
    photo = Photo.from_tiff(str(test_file), timestamp="2026-07-12")
    
    # The class should detect (C, H, W) and transpose it to (H, W, C)
    assert photo.data.shape == (10, 15, 3)
    assert photo.timestamp == "2026-07-12"


def test_from_tiff_list(tmp_path):
    """Test stacking a list of single-channel TIFFs into one (H, W, C) photo."""
    paths = []
    # Create 3 separate 10x10 monochrome images
    for i in range(3):
        file_path = tmp_path / f"band_{i}.tif"
        # Each band gets a unique value (0, 1, 2)
        tifffile.imwrite(str(file_path), np.full((10, 10), i, dtype=np.uint8))
        paths.append(str(file_path))
        
    photo = Photo.from_tiff(paths)
    
    # They should be stacked sequentially on the last axis
    assert photo.data.shape == (10, 10, 3)
    assert np.all(photo.data[:, :, 0] == 0)
    assert np.all(photo.data[:, :, 2] == 2)


# ==============================================================================
# RAW INGESTION TESTS (Mocked)
# ==============================================================================

@patch('pam.core.photo.rawpy.imread')
@patch('pam.core.photo.exifread.process_file')
def test_from_raw_mocked(mock_exif, mock_rawpy, tmp_path):
    """
    Test the RAW loading pipeline without needing a real .CR2 file.
    Mocks exifread to simulate metadata extraction and rawpy to simulate processing.
    """
    dummy_raw_path = tmp_path / "dummy_image.CR2"
    dummy_raw_path.touch()  # Create an empty file to satisfy `open()`

    # 1. Setup the Exifread Mock
    # Simulate exifread finding a DateTime tag
    mock_tag = MagicMock()
    mock_tag.__str__.return_value = "2026:07:12 10:00:00"
    mock_exif.return_value = {'EXIF DateTimeOriginal': mock_tag}

    # 2. Setup the Rawpy Mock
    # Simulate rawpy.imread() acting as a context manager and returning an array
    mock_raw_instance = MagicMock()
    mock_raw_instance.postprocess.return_value = np.ones((20, 20, 3))
    mock_rawpy.return_value.__enter__.return_value = mock_raw_instance

    # 3. Execute the function
    photo = Photo.from_raw(str(dummy_raw_path))

    # 4. Verify outcomes
    assert photo.timestamp == "2026:07:12 10:00:00"
    assert photo.data.shape == (20, 20, 3)
    
    # Verify that rawpy was called with the correct quality parameters
    mock_raw_instance.postprocess.assert_called_once_with(
        use_camera_wb=True, 
        no_auto_bright=True, 
        bright=1.0, 
        demosaic_algorithm=mock_raw_instance.postprocess.call_args.kwargs['demosaic_algorithm'],
        output_bps=16
    )

@patch('pam.core.photo.rawpy.imread')
def test_from_raw_reads_bands_from_their_bayer_pixel(mock_rawpy, tmp_path):
    """Channel i comes from the Bayer pixel of band i, whatever the band order (NIR camera)."""
    from pam.config.settings import BandConfig
    raw = np.stack([np.full((4, 4), v) for v in (10, 20, 30)], axis=-1)     # R, G, B
    mock_rawpy.return_value.__enter__.return_value.postprocess.return_value = raw
    band = dict(min_val=0, max_val=100, gain=1.0, offset=0.0, transmitivity=1.0)
    bands = {"nir_red": BandConfig(wavelength=0.81, raw_channel="blue", **band),
             "nir_green": BandConfig(wavelength=0.76, raw_channel="green", **band),
             "nir_blue": BandConfig(wavelength=0.72, raw_channel="red", **band)}

    photo = Photo.from_raw(str(tmp_path / "x.CR2"), timestamp="t", spectral_channels=bands)

    assert photo.get_channel("nir_red")[0][0, 0] == 30
    assert photo.get_channel("nir_blue")[0][0, 0] == 10
    assert photo.get_channel("nir_green")[1] == 0.76


@patch('pam.core.photo.rawpy.imread')
def test_from_raw_requires_raw_channel(mock_rawpy, tmp_path):
    from pam.config.settings import BandConfig
    bands = {"vis_red": BandConfig(0.6, 0, 100, 1.0, 0.0, 1.0)}
    with pytest.raises(ValueError, match="raw_channel"):
        Photo.from_raw(str(tmp_path / "x.CR2"), timestamp="t", spectral_channels=bands)


def test_band_config_rejects_unknown_raw_channel():
    from pam.config.settings import BandConfig
    with pytest.raises(ValueError, match="raw_channel"):
        BandConfig(0.6, 0, 100, 1.0, 0.0, 1.0, raw_channel="nir")
