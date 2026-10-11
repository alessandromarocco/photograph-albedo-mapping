"""
Unit tests for pam.core.camera.

This test suite covers the initialization of the Camera object, the correct
application of configuration parameters, and the complex vector mathematics 
used to generate the 3D-to-2D translation and viewing matrices (Ttrans, Tview).
"""

import pytest
import numpy as np

# Local application imports
from pam.core.camera import Camera


# ==============================================================================
# FIXTURES & MOCKS (Isolating the Camera from other modules)
# ==============================================================================

class MockConfig:
    """A lightweight mock of the GeorefConfig dataclass."""
    def __init__(self, roll=0.0):
        # Camera positioned at X=500100, Y=8000100, Z=4500
        self.obscoords = [500100.0, 8000100.0, 4500.0]
        # Looking down towards X=500000, Y=8000000, Z=4000
        self.tgtcoords = [500000.0, 8000000.0, 4000.0]
        self.roll = roll
        self.focallength = 50.0
        self.fheight = 3000
        self.fwidth = 4000

class MockDEM:
    """A lightweight mock of the DEM class to provide corner coordinates."""
    def __init__(self):
        # The South-East origin reference for the projection math
        self.xmin = 500000.0
        self.ymin = 8000000.0


@pytest.fixture
def base_config():
    return MockConfig(roll=0.0)

@pytest.fixture
def rolled_config():
    return MockConfig(roll=5.0)

@pytest.fixture
def mock_dem():
    return MockDEM()


# ==============================================================================
# CAMERA INITIALIZATION TESTS
# ==============================================================================

def test_camera_initialization_no_dem(base_config):
    """Test that the camera initializes intrinsic/extrinsic properties correctly without computing matrices."""
    cam = Camera(base_config, dem=None)
    
    assert cam.focal == 50.0
    assert cam.w == 4000
    assert cam.h == 3000
    assert cam.roll == 0.0
    assert np.array_equal(cam.coords, np.array([500100.0, 8000100.0, 4500.0]))
    assert np.array_equal(cam.tgtcoords, np.array([500000.0, 8000000.0, 4000.0]))
    
    # Matrices should be empty because no DEM was passed
    assert cam.Ttrans is None
    assert cam.Tview is None
    assert cam.vis is None

def test_camera_initialization_with_dem(base_config, mock_dem):
    """Test that providing a DEM immediately triggers projection matrix computations."""
    cam = Camera(base_config, dem=mock_dem)
    
    assert cam.Ttrans is not None
    assert cam.Tview is not None
    assert cam.Ttrans.shape == (4, 4)
    assert cam.Tview.shape == (4, 4)


# ==============================================================================
# MATRIX COMPUTATION TESTS (Ttrans and Tview)
# ==============================================================================

def test_translation_matrix_math(base_config, mock_dem):
    """
    Verify that Ttrans perfectly translates the camera position relative 
    to the DEM's X/Y origin (xmin, ymin).
    """
    cam = Camera(base_config, dem=mock_dem)
    
    # Camera X = 500100, DEM xmin = 500000 -> Relative X = 100
    # Camera Y = 8000100, DEM ymin = 8000000 -> Relative Y = 100
    # Camera Z = 4500, DEM zmin is ignored here -> Relative Z = 4500
    
    expected_ttrans = np.array([
        [1, 0, 0, -100.0],
        [0, 1, 0, -100.0],
        [0, 0, 1, -4500.0],
        [0, 0, 0, 1]
    ], dtype=np.double)
    
    assert np.allclose(cam.Ttrans, expected_ttrans)

def test_viewing_matrix_orthogonality(base_config, mock_dem):
    """
    Verify that the U, V, and N vectors computed in Tview are unit vectors
    and are perfectly orthogonal to each other (dot products == 0).
    """
    cam = Camera(base_config, dem=mock_dem)
    Tview = cam.Tview
    
    # Extract the direction vectors from the transformation matrix
    U = Tview[0, 0:3]
    V = Tview[1, 0:3]
    N = Tview[2, 0:3]
    
    # 1. Check they are unit vectors (magnitude == 1)
    assert np.isclose(np.linalg.norm(U), 1.0)
    assert np.isclose(np.linalg.norm(V), 1.0)
    assert np.isclose(np.linalg.norm(N), 1.0)
    
    # 2. Check orthogonality (dot product of perpendicular vectors is 0)
    # Using atol (absolute tolerance) due to floating point arithmetic
    assert np.isclose(np.dot(U, V), 0.0, atol=1e-9)
    assert np.isclose(np.dot(V, N), 0.0, atol=1e-9)
    assert np.isclose(np.dot(U, N), 0.0, atol=1e-9)

def test_viewing_matrix_focal_length(base_config, mock_dem):
    """Verify that the focal length projection is correctly inserted into the 4th row of Tview."""
    cam = Camera(base_config, dem=mock_dem)
    
    # In Corripio's matrix, Tview[3, 2] should be 1 / focal_length
    expected_focal_component = 1 / base_config.focallength
    assert np.isclose(cam.Tview[3, 2], expected_focal_component)
    assert cam.Tview[3, 3] == 1.0


def test_camera_roll_correction(base_config, rolled_config, mock_dem):
    """
    Verify that introducing a camera roll alters the U and V vectors 
    in the viewing matrix, but leaves the N (viewing direction) vector unchanged.
    """
    cam_flat = Camera(base_config, dem=mock_dem)
    cam_rolled = Camera(rolled_config, dem=mock_dem)
    
    U_flat = cam_flat.Tview[0, 0:3]
    U_rolled = cam_rolled.Tview[0, 0:3]
    
    N_flat = cam_flat.Tview[2, 0:3]
    N_rolled = cam_rolled.Tview[2, 0:3]
    
    # N vector (where the camera is pointing) should be identical
    assert np.allclose(N_flat, N_rolled)
    
    # U vector (the horizontal plane of the sensor) must change due to roll
    assert not np.allclose(U_flat, U_rolled)


# ==============================================================================
# SETTER/GETTER TESTS
# ==============================================================================

def test_viewshed_assignment(base_config):
    """Verify the set_vsh and get_vsh methods correctly assign and return the mask."""
    cam = Camera(base_config)
    
    # Create a dummy viewshed object (a simple string or array works for this test)
    dummy_viewshed = "MockRasterViewshed"
    
    cam.set_vsh(dummy_viewshed)
    assert cam.get_vsh() == "MockRasterViewshed"
    assert cam.vis == "MockRasterViewshed"