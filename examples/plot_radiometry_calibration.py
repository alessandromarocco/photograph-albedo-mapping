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
from pam.radiometry.calibration import load_rsr

REPO_DIR = Path(pam.__file__).resolve().parents[1]

config_vis = CameraConfig.from_yaml(REPO_DIR / "data" / "camsettings_vis.yaml")
config_nir = CameraConfig.from_yaml(REPO_DIR / "data" / "camsettings_nir.yaml")

# Calibration of the six channels of both cameras
bands = {**config_vis.bands, **config_nir.bands}

# %%
# Relative spectral responses
# ---------------------------
# Measured at IPAG with the SHINE spectrogonioradiometer. Each curve is normalized by its
# area before integrating the incident irradiance over the channel.
from pam.visualization.radiometry import plot_calibration_lines, plot_rsr

# RSR file paths in the configurations are relative to the repository root
rsr = {}
for config in (config_vis, config_nir):
    rsr.update(load_rsr(REPO_DIR / config.rsr_file, config.bands))

plot_rsr(rsr)

# %%
# Radiometric calibration
# -----------------------
# Linear fits ``L = gain * DN - offset`` derived from Spectralon panels. Solid lines show
# the valid DN range; pixels outside it are discarded.
plot_calibration_lines(bands)
