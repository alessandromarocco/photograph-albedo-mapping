"""
Unit tests for pam.geometry.pose (camera pose fitting on ground control points).

The fit is checked on a synthetic camera: GCPs are projected with a known pose, the pose
is perturbed and must be recovered. Reproduction of the legacy GCPoptimizer on the Zongo
GCPs (identical parameters and objective) is checked on real data, outside the suite.
"""

import numpy as np
import pytest
import yaml

# Local application imports
from pam.config.settings import CameraConfig
from pam.core.raster import DEM
from pam.geometry.pose import (POSE_PARAMETERS, GroundControlPoints, config_with_pose,
                               fit_camera_pose, gcp_residuals, load_gcps, pose_vector,
                               project_gcps, save_pose)

IMAGE_SHAPE = (2602, 3906)     # Canon EOS 400D RAW, as loaded by Photo


@pytest.fixture
def dem():
    return DEM(np.full((100, 100), 5000.0), 100, 100, xmin=590000.0, ymin=8199000.0,
               dl=10.0, crs="EPSG:32719")


@pytest.fixture
def true_config():
    """Camera 600 m south of a target, looking slightly down (NIR camera geometry)."""
    return CameraConfig(camera_id="nir", obscoords=np.array([590500.0, 8199100.0, 5150.0]),
                        tgtcoords=np.array([590500.0, 8199700.0, 5050.0]), roll=1.0,
                        focallength=0.018, fwidth=0.0222, fheight=0.0148)


@pytest.fixture
def gcps(dem, true_config):
    """Eight GCPs spread over the field of view, pointed exactly."""
    world = np.array([[590300, 8199600, 5000], [590700, 8199650, 5020], [590450, 8199800, 5100],
                      [590600, 8199900, 5150], [590250, 8199900, 5120], [590750, 8199500, 5000],
                      [590500, 8199550, 5010], [590400, 8199700, 5060]], dtype=float)
    empty = GroundControlPoints(labels=[], world=world, pixels=np.zeros((len(world), 2)))
    pixels = project_gcps(true_config, dem, empty, IMAGE_SHAPE)
    return GroundControlPoints(labels=[f"p{i}" for i in range(len(world))],
                               world=world, pixels=pixels)


def test_target_projects_on_image_centre(dem, true_config):
    """Without roll, the target is at the image centre (up to the Earth-curvature drop)."""
    config = config_with_pose(true_config, pose_vector(true_config) * [0, 1, 1, 1, 1, 1, 1])
    target = GroundControlPoints(["t"], config.tgtcoords[None, :], np.zeros((1, 2)))
    np.testing.assert_allclose(project_gcps(config, dem, target, IMAGE_SHAPE),
                               [[IMAGE_SHAPE[1] / 2, IMAGE_SHAPE[0] / 2]], atol=0.5)


def test_roll_shifts_target_off_centre(dem, true_config):
    """
    Legacy roll (Corripio 2004): tan(roll) is added to the vertical component of the
    image x axis, which is then no longer orthogonal to a tilted viewing direction. With
    1° roll and a 9.5° downward view, the target moves ~9 px horizontally.
    """
    target = GroundControlPoints(["t"], true_config.tgtcoords[None, :], np.zeros((1, 2)))
    u, v = project_gcps(true_config, dem, target, IMAGE_SHAPE)[0]
    assert u - IMAGE_SHAPE[1] / 2 == pytest.approx(9.1, abs=0.1)
    assert v == pytest.approx(IMAGE_SHAPE[0] / 2, abs=0.5)


def test_pose_vector_round_trip(true_config):
    pose = pose_vector(true_config)
    assert pose.tolist()[0] == 1.0 and len(pose) == len(POSE_PARAMETERS)
    moved = config_with_pose(true_config, pose + 1.0)
    assert moved.roll == 2.0 and true_config.roll == 1.0        # input not modified
    np.testing.assert_allclose(pose_vector(moved), pose + 1.0)


def test_fit_recovers_perturbed_pose(dem, true_config, gcps):
    """Target and roll perturbed, camera position known (e.g. GNSS): pose recovered."""
    start = config_with_pose(true_config, pose_vector(true_config) + [1.5, 15, -20, 10, 0, 0, 0])
    assert np.mean(gcp_residuals(start, dem, gcps, IMAGE_SHAPE)) > 50

    fit = fit_camera_pose(start, dem, gcps, IMAGE_SHAPE,
                          free=("roll", "target_x", "target_y", "target_z"))

    assert fit.mean_error < 0.5
    assert fit.rmse >= fit.mean_error
    np.testing.assert_array_equal(fit.config.obscoords, start.obscoords)
    assert fit.free == ("roll", "target_x", "target_y", "target_z")
    assert fit.config.roll == pytest.approx(true_config.roll, abs=0.05)


def test_fit_rejects_unknown_parameter(dem, true_config, gcps):
    with pytest.raises(ValueError, match="focal"):
        fit_camera_pose(true_config, dem, gcps, IMAGE_SHAPE, free=("roll", "focal"))


def test_load_gcps_csv(tmp_path):
    """CSV written by the GCP pointing tool (interface contract)."""
    path = tmp_path / "gcps.csv"
    path.write_text("label,px_x,px_y,real_x,real_y,real_z\n"
                    "refuge,3006.0,901.0,592113,8200383,5223\n"
                    "tentes,1854.0,470.0,591774,8200505,5351\n")
    gcps = load_gcps(path)
    assert gcps.labels == ["refuge", "tentes"]
    np.testing.assert_array_equal(gcps.world[1], [591774, 8200505, 5351])
    np.testing.assert_array_equal(gcps.pixels[0], [3006.0, 901.0])


def test_save_pose(dem, true_config, gcps, tmp_path):
    fit = fit_camera_pose(true_config, dem, gcps, IMAGE_SHAPE, free=("roll",))
    filename = tmp_path / "pose.yaml"
    save_pose(fit, filename, gcps)

    saved = yaml.safe_load(filename.read_text())
    assert saved["roll"] == pytest.approx(fit.config.roll)
    assert len(saved["obscoords"]) == 3
    assert set(saved["fit"]["residuals_px"]) == set(gcps.labels)
