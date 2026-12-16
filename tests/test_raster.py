"""
Unit and integration tests for pam.core.raster.

This test suite covers spatial metadata validation, coordinate transformations, 
terrain metrics calculations, and the multi-band I/O lifecycle for Raster, 
DEM, ProjectedChannel, and ProjectedStack classes.
"""

import os
import warnings
from datetime import timedelta

import pytest
import numpy as np

# Local application imports
from pam.core.raster import Raster, DEM, ProjectedChannel, ProjectedStack, polygon_mask


# ==============================================================================
# FIXTURES 
# ==============================================================================

@pytest.fixture
def sample_spatial_meta():
    """Provides consistent mock spatial metadata for a 100x100m zone (10m res)."""
    return {
        "cols": 10,
        "rows": 10,
        "xmin": 500000.0,
        "ymin": 800000.0,
        "dl": 10.0,
        "crs": "EPSG:32631"  # UTM Zone 31N (projected meters)
    }

@pytest.fixture
def sample_dem_data():
    """Generates a sloped 10x10 terrain array stepping from 4000m to 4099m."""
    return np.arange(4000, 4100).reshape(10, 10).astype(float)


# ==============================================================================
# RASTER BASE CLASS TESTS
# ==============================================================================

def test_raster_initialization(sample_spatial_meta):
    """Test that basic Raster structural attributes map correctly."""
    meta = sample_spatial_meta
    data = np.zeros((meta["rows"], meta["cols"]))
    
    raster = Raster(data, meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    
    assert raster.cols == 10
    assert raster.rows == 10
    assert raster.xmin == 500000.0
    assert raster.dl == 10.0
    assert raster.crs == "EPSG:32631"
    assert np.array_equal(raster.data, data)

def test_raster_new_from_known(sample_spatial_meta):
    """Verify metadata inheritance when copying an object with new data arrays."""
    meta = sample_spatial_meta
    raster1 = Raster(np.zeros((10, 10)), meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    
    new_data = np.ones((10, 10))
    raster2 = raster1.new_from_known(new_data)
    
    assert raster2.xmin == raster1.xmin
    assert raster2.crs == raster1.crs
    assert np.array_equal(raster2.data, new_data)

def test_polygon_mask_selects_cell_centres_inside(sample_spatial_meta, tmp_path):
    """A polygon read from a file marks the cells whose centre it contains, row 0 north."""
    import geopandas as gpd
    from shapely.geometry import box

    meta = sample_spatial_meta
    raster = Raster(np.zeros((10, 10)), meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    # South-west corner block: columns 0-2, the 3 southernmost rows (7-9)
    outline = gpd.GeoDataFrame(geometry=[box(500000.0, 800000.0, 500030.0, 800030.0)], crs=meta["crs"])
    outline.to_file(tmp_path / "outline.gpkg", driver="GPKG")

    mask = polygon_mask(raster, tmp_path / "outline.gpkg")

    expected = np.zeros((10, 10), dtype=bool)
    expected[7:, :3] = True
    assert np.array_equal(mask, expected)


def test_polygon_mask_reprojects_the_polygons(sample_spatial_meta):
    """Polygons in another CRS are reprojected to the raster CRS."""
    import geopandas as gpd
    from shapely.geometry import box

    meta = sample_spatial_meta
    raster = Raster(np.zeros((10, 10)), meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    outline = gpd.GeoDataFrame(geometry=[box(500000.0, 800000.0, 500030.0, 800030.0)], crs=meta["crs"])

    assert np.array_equal(polygon_mask(raster, outline.to_crs("EPSG:4326")), polygon_mask(raster, outline))


def test_raster_save_and_load_lifecycle(sample_spatial_meta, tmp_path):
    """Integration test checking physical GeoTIFF writing and reading via Rasterio."""
    meta = sample_spatial_meta
    test_file = tmp_path / "test_raster.tif"
    data = np.random.rand(10, 10).astype(np.float32)
    
    # Instantiate, save, and reload
    raster_out = Raster(data, meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    raster_out.save_tiff(str(test_file))
    
    assert os.path.exists(test_file)
    
    raster_in = Raster.load_tiff(str(test_file))
    
    # Assert spatial preservation
    assert raster_in.cols == meta["cols"]
    assert raster_in.rows == meta["rows"]
    assert raster_in.xmin == meta["xmin"]
    assert raster_in.ymin == meta["ymin"]
    assert raster_in.dl == meta["dl"]
    # Check data payload matches tolerance bounds
    assert np.allclose(raster_in.data, data)


# ==============================================================================
# DEM CLASS TESTS
# ==============================================================================

def test_dem_center_coordinates(sample_spatial_meta, sample_dem_data):
    """Verify center tracking arithmetic matches grid extent bounds."""
    meta = sample_spatial_meta
    dem = DEM(sample_dem_data, meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    
    cx, cy = dem.get_center_coordinates()
    
    # Extent: Width = 100m, Height = 100m
    # Center = min + (extent / 2)
    assert cx == 500050.0
    assert cy == 800050.0

def test_dem_coordinates_to_indices(sample_spatial_meta, sample_dem_data):
    """Confirm UTM coordinate projection mapping handles matrix row inversion safely."""
    meta = sample_spatial_meta
    dem = DEM(sample_dem_data, meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    
    # Test top-left cell boundary (North-West edge)
    ymax = meta["ymin"] + (meta["rows"] * meta["dl"]) # 8000100.0
    row, col = dem.coordinates_to_indices(meta["xmin"], ymax)
    assert row == 0
    assert col == 0

    # Test center pixel tracking using rounding math rules
    row_c, col_c = dem.coordinates_to_indices(500053.0, 800047.0)
    assert row_c == 5
    assert col_c == 5

def test_dem_get_elevation_from_coordinates(sample_spatial_meta, sample_dem_data):
    """Verify point coordinate index queries successfully extract exact data payloads."""
    meta = sample_spatial_meta
    dem = DEM(sample_dem_data, meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    
    # The top-left corner corresponds to index row=0, col=0 in sample_dem_data, which evaluates to 4000.0
    ymax = meta["ymin"] + (meta["rows"] * meta["dl"])
    elev = dem.get_elevation_from_coordinates(meta["xmin"], ymax)
    assert elev == 4000.0

    # Verify query arrays return matching vector output blocks
    elev_arr = dem.get_elevation_from_coordinates([meta["xmin"], 999999.0], [ymax, 0.0])
    assert isinstance(elev_arr, np.ndarray)
    assert elev_arr[0] == 4000.0
    assert np.isnan(elev_arr[1]) # Out of bounds points drop safely to NaN

def test_dem_get_look_up_table(sample_spatial_meta, sample_dem_data):
    """Verify LUT node sizing logic respects minimum boundaries safely."""
    meta = sample_spatial_meta
    dem = DEM(sample_dem_data, meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    
    lut = dem.get_look_up_table(step_size=50)
    
    assert isinstance(lut, np.ndarray)
    assert len(lut) >= 3  # Checks floor constraint triggers successfully
    assert lut[0] < np.min(sample_dem_data)
    assert lut[-1] > np.max(sample_dem_data)

def test_dem_convert_coordinates_to_lon_lat(sample_spatial_meta, sample_dem_data):
    """Verify WGS84 coordinates coordinate projection transforms execute correctly."""
    meta = sample_spatial_meta
    dem = DEM(sample_dem_data, meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    
    cx, cy = dem.get_center_coordinates()
    lon, lat = dem.convert_coordinates_to_lon_lat(cx, cy)
    print(cx, cy)
    
    # Verify bounds align with expected UTM zone mapping (https://epsg.io/32631)
    assert 0 <= lon <= 6
    assert 0.0 <= lat <= 84


# ==============================================================================
# PROJECTED CHANNEL & STACK TESTS
# ==============================================================================

def test_projected_channel_initialization(sample_spatial_meta):
    """Test channel metadata mapping handles timestamps and band naming."""
    meta = sample_spatial_meta
    base = Raster(np.zeros((10,10)), meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    
    ch = ProjectedChannel(np.ones((10,10)), base, wavelength=0.46, channel_name="vis_blue", timestamp="2026:07:12 12:00:00")
    
    assert ch.wavelength == 0.46
    assert ch.channel_name == "vis_blue"
    assert ch.timestamp == "2026:07:12 12:00:00"
    assert np.all(ch.data == 1.0)

def test_projected_stack_channel_aggregation(sample_spatial_meta):
    """Confirm channel sorting blocks sequence wavelengths incrementally automatically."""
    meta = sample_spatial_meta
    base = Raster(np.zeros((10,10)), meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    stack = ProjectedStack(base)
    
    ch_nir = ProjectedChannel(np.ones((10,10)) * 2, base, wavelength=0.81, channel_name="nir_red", timestamp="2026:07:12")
    ch_blue = ProjectedChannel(np.ones((10,10)) * 1, base, wavelength=0.46, channel_name="vis_blue", timestamp="2026:07:12")
    
    # Intentionally add out of sequence order to test sort algorithm blocks
    stack.add_channels([ch_nir, ch_blue])
    
    assert stack.channel_names == ["vis_blue", "nir_red"]
    assert stack.wavelengths == [0.46, 0.81]
    assert stack.timestamp == "2026:07:12"
    assert stack.data.shape == (10, 10, 2)
    assert np.all(stack.data[:, :, 0] == 1.0) # Blue must sort first
    assert np.all(stack.data[:, :, 1] == 2.0) # NIR must sort second


def _add_vis_then_nir(base, vis_time, nir_time, **stack_kwargs):
    """Builds a stack from one VIS and one NIR channel with the given capture times."""
    stack = ProjectedStack(base, **stack_kwargs)
    stack.add_channels([ProjectedChannel(np.ones((10, 10)), base, wavelength=0.46,
                                         channel_name="vis_blue", timestamp=vis_time)])
    stack.add_channels([ProjectedChannel(np.ones((10, 10)), base, wavelength=0.81,
                                         channel_name="nir_red", timestamp=nir_time)])
    return stack


def test_projected_stack_timestamps_within_tolerance(sample_spatial_meta):
    """VIS and NIR photos taken 23 s apart are accepted silently; the stack keeps the VIS time."""
    meta = sample_spatial_meta
    base = Raster(np.zeros((10,10)), meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stack = _add_vis_then_nir(base, "2023:10:11 18:19:12", "2023:10:11 18:19:35")

    assert stack.timestamp == "2023:10:11 18:19:12"


def test_projected_stack_timestamps_beyond_tolerance(sample_spatial_meta):
    """A capture time difference beyond the tolerance raises a warning."""
    meta = sample_spatial_meta
    base = Raster(np.zeros((10,10)), meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])

    with pytest.warns(UserWarning, match="capture times differ"):
        _add_vis_then_nir(base, "2023:10:11 18:19:12", "2023:10:11 18:19:35",
                          time_tolerance=timedelta(seconds=10))

    with pytest.warns(UserWarning, match="capture times differ"):
        _add_vis_then_nir(base, "2023:10:11 18:19:12", "2023:10:11 21:19:12")


def test_projected_stack_missing_timestamp_warns(sample_spatial_meta):
    """A channel without capture time added to a timestamped stack raises a warning."""
    meta = sample_spatial_meta
    base = Raster(np.zeros((10,10)), meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])

    with pytest.warns(UserWarning, match="capture times differ"):
        _add_vis_then_nir(base, "2023:10:11 18:19:12", None)

def test_projected_stack_get_set_channel(sample_spatial_meta):
    """Test updating data matrices targets indexes precisely across bands."""
    meta = sample_spatial_meta
    base = Raster(np.zeros((10,10)), meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    stack = ProjectedStack(base)
    
    ch = ProjectedChannel(np.zeros((10,10)), base, wavelength=0.55, channel_name="green")
    stack.add_channels([ch])
    
    update_data = np.ones((10, 10)) * 5.0
    stack.set_channel(update_data, 0.55)
    
    assert np.all(stack.get_channel_data(0.55) == 5.0)

def test_projected_stack_get_rgb(sample_spatial_meta):
    """Channels are returned in (red, green, blue) order, without rescaling."""
    meta = sample_spatial_meta
    base = Raster(np.zeros((10,10)), meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    stack = ProjectedStack(base)
    
    # Populate dummy 16-bit payload values to cross-check rescaling logic
    ch_b = ProjectedChannel(np.full((10,10), 65535.0), base, wavelength=0.46)
    ch_g = ProjectedChannel(np.full((10,10), 32767.5), base, wavelength=0.53)
    ch_r = ProjectedChannel(np.full((10,10), 0.0), base, wavelength=0.60)
    stack.add_channels([ch_b, ch_g, ch_r])
    
    rgb = stack.get_rgb(r_idx=2, g_idx=1, b_idx=0)
    
    assert rgb.shape == (10, 10, 3)
    assert np.allclose(rgb[:, :, 0], 0.0)       # red (0.60 µm)
    assert np.allclose(rgb[:, :, 1], 32767.5)   # green
    assert np.allclose(rgb[:, :, 2], 65535.0)   # blue (0.46 µm)

def test_projected_stack_file_io_lifecycle(sample_spatial_meta, tmp_path):
    """Verifies multi-band tiff writing, tag serialization and accurate unpacking."""
    meta = sample_spatial_meta
    stack_file = tmp_path / "stack.tif"
    base = Raster(None, meta["cols"], meta["rows"], meta["xmin"], meta["ymin"], meta["dl"], meta["crs"])
    
    stack_out = ProjectedStack(base)
    stack_out.timestamp = "2026:07:12 12:00:00"
    
    ch1 = ProjectedChannel(np.random.rand(10,10).astype(np.float32), base, wavelength=0.46, channel_name="b1", timestamp=stack_out.timestamp)
    ch2 = ProjectedChannel(np.random.rand(10,10).astype(np.float32), base, wavelength=0.53, channel_name="b2", timestamp=stack_out.timestamp)
    stack_out.add_channels([ch1, ch2])
    
    # Save stack with internal metadata headers mapped to custom tiff tags
    stack_out.save_tiff(str(stack_file))
    
    # Re-import stack and assert metadata integrity extraction
    stack_in = ProjectedStack.load_tiff(str(stack_file))
    
    assert stack_in.timestamp == "2026:07:12 12:00:00"
    assert stack_in.channel_names == ["b1", "b2"]
    assert stack_in.wavelengths == [0.46, 0.53]
    assert stack_in.data.shape == (10, 10, 2)
    assert np.allclose(stack_in.data, stack_out.data)