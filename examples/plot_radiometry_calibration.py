"""
Camera radiometric calibration
==============================

Shows the spectral and radiometric characterization of the two cameras: the relative
spectral response (RSR) of each channel, and the linear calibration converting raw
digital numbers (DN) into radiance.

Uses only the camera configurations and RSR files of the repository's ``data/`` folder.
"""

# %%
# Camera configurations
# ---------------------
# Each band of a camera configuration holds its central wavelength, valid DN range,
# calibration gain and offset, and the transmittance of the protective glass.
from pathlib import Path

import pam
from pam.config.settings import CameraConfig
from pam.radiometry.calibration import RadiometricConverter

REPO_DIR = Path(pam.__file__).resolve().parents[1]

config_vis = CameraConfig.from_yaml(REPO_DIR / "data" / "camsettings_vis.yaml")
config_nir = CameraConfig.from_yaml(REPO_DIR / "data" / "camsettings_nir.yaml")

# RSR file paths in the configurations are relative to the repository root
for config in (config_vis, config_nir):
    config.update(rsr_file=str(REPO_DIR / config.rsr_file))

calibrator = RadiometricConverter()
calibrator.add_camera_calibration(config_vis)
calibrator.add_camera_calibration(config_nir)

# %%
# Relative spectral responses
# ---------------------------
# Measured at IPAG with the SHINE spectrogonioradiometer. Each curve is normalized by its
# area before integrating the incident irradiance over the channel.
from pam.visualization.radiometry import plot_calibration_lines, plot_rsr

plot_rsr(calibrator)

# %%
# Radiometric calibration
# -----------------------
# Linear fits ``L = gain * DN - offset`` derived from Spectralon panels. Solid lines show
# the valid DN range; pixels outside it are discarded.
plot_calibration_lines(calibrator)
