"""
Camera pose fitting on Ground Control Points (GCPs) for Photograph Albedo Mapping (PAM).

The camera pose (position, image-centre target, roll) is adjusted so that the GCPs,
projected with the monoplotting model, fall on the pixels where they were pointed on the
photograph (report §4.2). The objective is the mean pixel distance between pointed and
projected GCPs, minimized with L-BFGS-B.

GCPs are pointed with the separate GCP pointing tool, which writes a CSV with the columns
``real_x, real_y, real_z`` (DEM CRS, meters) and ``px_x, px_y`` (pixel column from the
left, row from the top), plus an optional ``label``. This file is the interface contract
between the two projects.

The pose fit reproduces the legacy ``GCPoptimizer.py`` exactly (same objective, same
L-BFGS-B path, identical parameters on the Zongo 2023 VIS and NIR GCPs). Note that the
gradient is estimated by finite differences with an absolute step of 1e-8 on UTM
coordinates (~1e6 m): the optimizer path is sensitive to last-bit rounding, and the fitted
pose is a local optimum close to the initial guess. Position and target are strongly
correlated; fix the position (`free`) when it is measured.
"""

# Standard library imports
from dataclasses import dataclass, replace

# Third-party library imports
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

# Local application imports
from pam.core.camera import Camera
from pam.geometry.projection import project_points

# Pose vector: roll (degrees), target (x, y, z) and camera position (x, y, z), in meters
POSE_PARAMETERS = ("roll", "target_x", "target_y", "target_z",
                   "position_x", "position_y", "position_z")


@dataclass(frozen=True)
class GroundControlPoints:
    """
    Ground control points pointed on a photograph.

    Attributes:
        labels (list[str]): Point names.
        world (numpy.ndarray): (N, 3) real-world coordinates (DEM CRS, meters).
        pixels (numpy.ndarray): (N, 2) pointed pixels (column, row from the top).
    """
    labels: list
    world: np.ndarray
    pixels: np.ndarray


@dataclass(frozen=True)
class PoseFit:
    """
    Result of a camera pose fit.

    Attributes:
        config (CameraConfig): Camera configuration with the fitted pose.
        residuals (numpy.ndarray): Pixel distance of each GCP after the fit.
        initial_residuals (numpy.ndarray): Pixel distance of each GCP before the fit.
        free (tuple): Names of the fitted pose parameters (`POSE_PARAMETERS`).
        result (scipy.optimize.OptimizeResult): Optimizer output.
    """
    config: object
    residuals: np.ndarray
    initial_residuals: np.ndarray
    free: tuple
    result: object

    @property
    def mean_error(self):
        """Mean pixel distance (the minimized objective)."""
        return float(np.mean(self.residuals))

    @property
    def rmse(self):
        """Root mean square pixel distance."""
        return float(np.sqrt(np.mean(self.residuals**2)))


def load_gcps(filename):
    """
    Loads GCPs from the CSV of the GCP pointing tool.

    Args:
        filename (str or Path): CSV with columns real_x, real_y, real_z, px_x, px_y
                                (and optionally label).

    Returns:
        GroundControlPoints: The points.
    """
    df = pd.read_csv(filename)
    labels = (df["label"].astype(str).tolist() if "label" in df
              else [str(i) for i in range(len(df))])
    return GroundControlPoints(
        labels=labels,
        world=df[["real_x", "real_y", "real_z"]].to_numpy(dtype=float),
        pixels=df[["px_x", "px_y"]].to_numpy(dtype=float),
    )


def pose_vector(config):
    """Pose of a camera configuration as a vector ordered as `POSE_PARAMETERS`."""
    return np.concatenate([[config.roll], config.tgtcoords, config.obscoords]).astype(float)


def config_with_pose(config, pose):
    """
    Copy of a camera configuration with another pose.

    Args:
        config (CameraConfig): Camera configuration.
        pose (array-like): Pose vector ordered as `POSE_PARAMETERS`.

    Returns:
        CameraConfig: New configuration (the input is not modified).
    """
    pose = np.asarray(pose, dtype=float)
    return replace(config, roll=float(pose[0]), tgtcoords=pose[1:4].copy(),
                   obscoords=pose[4:7].copy())


def project_gcps(config, dem, gcps, image_shape):
    """
    Projects the GCPs on the image with a camera configuration.

    Args:
        config (CameraConfig): Camera configuration (pose and sensor).
        dem (DEM): DEM giving the origin of the camera matrices.
        gcps (GroundControlPoints): The points.
        image_shape (tuple): Image size (rows, cols) in pixels.

    Returns:
        numpy.ndarray: (N, 2) projected pixels (column, row from the top).
    """
    return project_points(Camera(config, dem), dem, gcps.world, image_shape)


def gcp_residuals(config, dem, gcps, image_shape):
    """
    Pixel distance between pointed and projected GCPs.

    Returns:
        numpy.ndarray: (N,) distances in pixels.
    """
    projected = project_gcps(config, dem, gcps, image_shape)
    return np.sqrt(np.sum((projected - gcps.pixels)**2, axis=1))


def fit_camera_pose(config, dem, gcps, image_shape, free=POSE_PARAMETERS):
    """
    Fits the camera pose on GCPs (report §4.2).

    Minimizes the mean pixel distance between pointed and projected GCPs with L-BFGS-B,
    starting from the pose of `config`. Parameters not listed in `free` keep their
    value (e.g. a camera position measured by GNSS).

    Args:
        config (CameraConfig): Initial camera configuration.
        dem (DEM): DEM giving the origin of the camera matrices.
        gcps (GroundControlPoints): The points (at least as many as free parameters / 2).
        image_shape (tuple): Image size (rows, cols) in pixels, as loaded by `Photo`.
        free (tuple): Names of the pose parameters to fit (`POSE_PARAMETERS`).

    Returns:
        PoseFit: Fitted configuration, residuals and optimizer output.
    """
    unknown = set(free) - set(POSE_PARAMETERS)
    if unknown:
        raise ValueError(f"Unknown pose parameters {sorted(unknown)}; use {POSE_PARAMETERS}.")
    free = tuple(name for name in POSE_PARAMETERS if name in free)
    index = [POSE_PARAMETERS.index(name) for name in free]
    initial = pose_vector(config)

    def objective(values):
        pose = initial.copy()
        pose[index] = values
        return np.mean(gcp_residuals(config_with_pose(config, pose), dem, gcps, image_shape))

    result = minimize(objective, initial[index], method="L-BFGS-B")

    pose = initial.copy()
    pose[index] = result.x
    fitted = config_with_pose(config, pose)
    return PoseFit(
        config=fitted,
        residuals=gcp_residuals(fitted, dem, gcps, image_shape),
        initial_residuals=gcp_residuals(config, dem, gcps, image_shape),
        free=free,
        result=result,
    )


def save_pose(fit, filename, gcps=None):
    """
    Writes a fitted pose as YAML: `obscoords`, `tgtcoords` and `roll` are ready to be copied
    into the `pose` block of the camera installation file.

    Args:
        fit (PoseFit): Pose fit.
        filename (str or Path): Output YAML.
        gcps (GroundControlPoints, optional): The points, to list per-GCP residuals.
    """
    report = {
        "obscoords": [float(v) for v in fit.config.obscoords],
        "tgtcoords": [float(v) for v in fit.config.tgtcoords],
        "roll": float(fit.config.roll),
        "fit": {
            "free_parameters": list(fit.free),
            "mean_error_px": round(fit.mean_error, 3),
            "rmse_px": round(fit.rmse, 3),
            "initial_mean_error_px": round(float(np.mean(fit.initial_residuals)), 3),
            "converged": bool(fit.result.success),
        },
    }
    if gcps is not None:
        report["fit"]["residuals_px"] = {label: round(float(r), 2)
                                         for label, r in zip(gcps.labels, fit.residuals)}
    with open(filename, "w") as stream:
        yaml.safe_dump(report, stream, sort_keys=False, allow_unicode=True)
