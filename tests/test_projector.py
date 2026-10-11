"""
Integration tests for pam.geometry.projection.

This test suite verifies the Projector class, ensuring that the 3D-to-2D
terrain mapping (dem_projection), point projection, and 2D-to-3D image mapping 
(img_projection) operate correctly without raising errors.
"""

import pytest
import numpy as np

# Local application imports
from pam.core.raster import DEM, Raster
from pam.core.camera import Camera
from pam.core.photo import Photo
from pam.geometry.projection import Projector


# ==============================================================================
# FIXTURES (Test Environment Setup)
# ==============================================================================

class MockConfig:
    """A lightweight mock configuration to generate valid projection matrices."""
    # Place camera to the South, looking North towards the center of the DEM
    obscoords = [50.0, -100.0, 50.0]
    tgtcoords = [50.0, 50.0, 0.0]
    roll = 0.0
    focallength = 50.0
    fheight = 100
    fwidth = 100


@pytest.fixture
def setup_pipeline_objects():
    """
    Creates a mathematically sound suite of core objects (DEM, Camera, Photo)
    to feed into the Projector.
    """
    # 1. DEM (10x10 grid, 10m pixels -> 100x100m extent)
    dem_data = np.zeros((10, 10))
    dem = DEM(dem_data, 10, 10, xmin=0.0, ymin=0.0, dl=10.0, crs="EPSG:32631")

    # 2. Camera (Automatically computes Ttrans and Tview upon initialization)
    config = MockConfig()
    cam = Camera(config, dem=dem)
    
    # Mock viewshed (All 1s, meaning everything is visible)
    vis_raster = Raster(np.ones((10, 10)), 10, 10, 0.0, 0.0, 10.0, "EPSG:32631")
    cam.set_vsh(vis_raster)

    # 3. Photo (100x100 pixels, 3 channels)
    img = Photo(np.ones((100, 100, 3)), timestamp="2026-07-12")

    return cam, img, dem


# ==============================================================================
# PROJECTOR TESTS
# ==============================================================================

def test_projector_initialization(setup_pipeline_objects):
    """Verify that the Projector binds the core objects and initializes masks to None."""
    cam, img, dem = setup_pipeline_objects
    proj = Projector(cam, img, dem)

    assert proj.cam is cam
    assert proj.img is img
    assert proj.dem is dem
    
    assert proj.valid_mask is None
    assert proj.valid_x is None
    assert proj.valid_y is None


def test_dem_projection(setup_pipeline_objects):
    """
    Verify that DEM projection successfully calculates the 2D pixel coordinates 
    for the terrain and applies the binary mask to the Photo object.
    """
    cam, img, dem = setup_pipeline_objects
    proj = Projector(cam, img, dem)

    # Execute the core Corripio (2004) math pipeline
    proj.dem_projection()

    # 1. Verify the projection masks were generated with the DEM's shape
    assert proj.valid_mask is not None
    assert proj.valid_mask.shape == (10, 10)
    assert proj.valid_mask.dtype == bool
    
    assert proj.valid_x is not None
    assert proj.valid_y is not None

    # 2. Verify the mask was handed back to the Photo object with the image's shape
    assert hasattr(img, 'dem_on_img')
    assert img.dem_on_img.shape == (100, 100)
    assert img.dem_on_img.dtype == np.uint8


def test_project_points(setup_pipeline_objects):
    """
    Verify that an arbitrary array of 3D real-world points is correctly
    transformed into a 2D array of (U, V) pixel coordinates.
    """
    cam, img, dem = setup_pipeline_objects
    proj = Projector(cam, img, dem)

    # Create 3 dummy 3D points (X, Y, Z)
    points_3d = np.array([
        [50.0, 50.0, 0.0],
        [60.0, 50.0, 10.0],
        [40.0, 60.0, 0.0]
    ])

    uv_coords = proj.project_points(points_3d)

    # Result should be an Nx2 array
    assert isinstance(uv_coords, np.ndarray)
    assert uv_coords.shape == (3, 2)
    
    # Check that the math executed safely without generating NaNs
    assert not np.isnan(uv_coords).any()


def test_img_projection(setup_pipeline_objects):
    """
    Verify that the reverse projection (Image to DEM) successfully unpacks
    the multi-band image into a list of georeferenced ProjectedChannel objects.
    """
    cam, img, dem = setup_pipeline_objects
    proj = Projector(cam, img, dem)

    # This should automatically call dem_projection() internally
    projected_channels = proj.img_projection()

    # The mock image has 3 bands, so it should return 3 spatial layers
    assert isinstance(projected_channels, list)
    assert len(projected_channels) == 3

    # Check properties of the first ProjectedChannel
    ch1 = projected_channels[0]
    
    # It must now match the DEM's spatial grid (10x10)
    assert ch1.data.shape == (10, 10)
    assert ch1.timestamp == "2026-07-12"
    
    # Since a spectral dictionary wasn't passed to the mock Photo, 
    # it should fall back to generic naming
    assert ch1.channel_name == "band_0"