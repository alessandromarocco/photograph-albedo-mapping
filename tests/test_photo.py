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
from pam.core.photo import (
    Photo, apply_raw_flip, clipped_photosites, clipping_levels, demosaic_bilinear)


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

def bayer_mosaic(rgb):
    """Samples an (H, W, 3) image on an RGGB Bayer pattern: (mosaic, colors)."""
    h, w, _ = rgb.shape
    colors = np.ones((h, w), dtype=np.uint8)            # green
    colors[0::2, 0::2] = 0                               # red
    colors[1::2, 1::2] = 2                               # blue
    colors[1::2, 0::2] = 3                               # second green
    channel = np.where(colors == 3, 1, colors)
    mosaic = np.take_along_axis(rgb, channel[:, :, None], axis=2)[:, :, 0]
    return mosaic.astype(float), colors


def fake_raw(mosaic, colors, black=(10, 10, 10, 10), white=1000, flip=0):
    """A rawpy RawPy stand-in exposing the attributes used by read_bayer_raw."""
    raw = MagicMock()
    raw.raw_image_visible = mosaic + np.asarray(black)[colors]
    raw.raw_colors_visible = colors
    raw.black_level_per_channel = list(black)
    raw.white_level = white
    raw.sizes.flip = flip
    raw.color_desc = b"RGBG"
    return raw


def test_demosaic_keeps_constant_colours_and_does_not_mix():
    rgb = np.zeros((8, 10, 3)); rgb[..., 0], rgb[..., 1], rgb[..., 2] = 100, 200, 300
    out = demosaic_bilinear(*bayer_mosaic(rgb))
    np.testing.assert_allclose(out, rgb)


def test_demosaic_is_exact_on_linear_gradients():
    """Bilinear interpolation reproduces a linear field away from the borders."""
    y, x = np.mgrid[0:12, 0:12].astype(float)
    rgb = np.stack([10 * x + y, 5 * y + 3, 2 * x + 7 * y], axis=-1)
    out = demosaic_bilinear(*bayer_mosaic(rgb))
    np.testing.assert_allclose(out[2:-2, 2:-2], rgb[2:-2, 2:-2], rtol=1e-6)


def test_demosaic_flags_saturated_photosites():
    rgb = np.full((8, 8, 3), 100.0)
    mosaic, colors = bayer_mosaic(rgb)
    saturated = np.zeros_like(colors, dtype=bool)
    saturated[4, 4] = True                       # a red photosite
    out = demosaic_bilinear(mosaic, colors, saturated)
    assert np.isnan(out[4, 4, 0]) and np.isnan(out[4, 5, 0]) and np.isnan(out[5, 5, 0])
    assert np.isfinite(out[4, 4, 1]) and np.isfinite(out[0, 0, 0])
    assert np.isnan(out[..., 0]).sum() == 9      # the photosite and its 8 neighbours


def clipped_scene(high, rng, n=200, size=(60, 80), black=256):
    """Raw mosaic: a smooth scene from black + 50 to 90 % of the range, `n` photosites per
    colour clipped at `high` (none if `high` is None)."""
    colors = bayer_mosaic(np.zeros(size + (3,)))[1]
    top = (high or 4095) - black
    mosaic = black + rng.uniform(50, 0.9 * top, size).round()
    if high is not None:
        for color in range(4):
            where = np.flatnonzero(colors == color)[:n]
            mosaic.flat[where] = high
    return mosaic, colors


@pytest.mark.parametrize("high", [3726, 4057, 12810, 15760])   # 12-bit 400D, 14-bit 5D II
def test_clipping_levels_found_in_the_image_whatever_the_bit_depth(high):
    mosaic, colors = clipped_scene(high, np.random.default_rng(0))
    levels = clipping_levels(mosaic, colors)
    assert all(level == (pytest.approx(np.nan, nan_ok=True), high) for level in levels.values())
    clipped = clipped_photosites(mosaic, colors, levels)
    assert clipped.sum() == 4 * 200


def test_no_clipping_without_pile_up():
    """A bright but unclipped image: nothing flagged, even above a nominal white level."""
    mosaic, colors = clipped_scene(None, np.random.default_rng(1))
    levels = clipping_levels(mosaic, colors)
    assert all(np.isnan(low) and np.isnan(high) for low, high in levels.values())
    assert not clipped_photosites(mosaic, colors, levels).any()


def test_clipping_at_the_bottom_of_the_range():
    mosaic, colors = clipped_scene(None, np.random.default_rng(2))
    mosaic[colors == 2] = np.maximum(mosaic[colors == 2], 900)   # blue clipped at 900
    levels = clipping_levels(mosaic, colors)
    assert levels[2][0] == 900 and np.isnan(levels[0][0])


def test_apply_raw_flip():
    a = np.arange(6).reshape(2, 3)
    assert apply_raw_flip(a, 0).shape == (2, 3)
    np.testing.assert_array_equal(apply_raw_flip(a, 6), [[3, 0], [4, 1], [5, 2]])   # clockwise
    np.testing.assert_array_equal(apply_raw_flip(a, 3), a[::-1, ::-1])
    with pytest.raises(ValueError):
        apply_raw_flip(a, 1)


@patch('pam.core.photo.rawpy.imread')
@patch('pam.core.photo.exifread.process_file')
def test_from_raw_reads_linear_bayer_values(mock_exif, mock_rawpy, tmp_path):
    """Black level subtracted, no colour processing, EXIF timestamp."""
    dummy_raw_path = tmp_path / "dummy_image.CR2"
    dummy_raw_path.touch()
    mock_tag = MagicMock()
    mock_tag.__str__.return_value = "2026:07:12 10:00:00"
    mock_exif.return_value = {'EXIF DateTimeOriginal': mock_tag}

    rgb = np.zeros((6, 8, 3)); rgb[..., 0], rgb[..., 1], rgb[..., 2] = 50, 120, 30
    mock_rawpy.return_value.__enter__.return_value = fake_raw(*bayer_mosaic(rgb), black=(256, 257, 256, 257))

    photo = Photo.from_raw(str(dummy_raw_path))

    assert photo.timestamp == "2026:07:12 10:00:00"
    assert all(np.isnan(low) and np.isnan(high) for low, high in photo.clipping_levels.values())
    assert photo.data.shape == (6, 8, 3)
    np.testing.assert_allclose(photo.data, rgb)


@patch('pam.core.photo.rawpy.imread')
def test_from_raw_flags_clipping_below_the_nominal_white_level(mock_rawpy, tmp_path):
    """ISO 160 on a 5D Mark II: clipped at 12 810, below LibRaw's white level (15 600)."""
    mosaic, colors = clipped_scene(12810, np.random.default_rng(3), black=1024)
    mock_rawpy.return_value.__enter__.return_value = fake_raw(
        mosaic - 1024, colors, black=(1024,) * 4, white=15600)
    photo = Photo.from_raw(str(tmp_path / "x.CR2"), timestamp="t")
    assert photo.clipping_levels[0][1] == 12810
    assert np.isnan(photo.data).any()


@patch('pam.core.photo.rawpy.imread')
def test_from_raw_reads_bands_from_their_bayer_pixel(mock_rawpy, tmp_path):
    """Channel i comes from the Bayer pixel of band i, whatever the band order (NIR camera)."""
    from pam.config.settings import BandConfig
    rgb = np.zeros((4, 4, 3)); rgb[..., 0], rgb[..., 1], rgb[..., 2] = 10, 20, 30
    mock_rawpy.return_value.__enter__.return_value = fake_raw(*bayer_mosaic(rgb))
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
