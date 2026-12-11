"""
Camera radiometric calibration
==============================

Shows the spectral and radiometric characterization of the two cameras: the relative
spectral response (RSR) of each channel, and the linear calibration converting raw
digital numbers (DN) into radiance.

Requires the camera files of the Zongo example dataset.
"""

# %%
# Camera configurations
# ---------------------
# The Zongo example dataset is the folder given by the ``PAM_ZONGO_DATA`` environment
# variable (by default ``pam_workspace/dataset`` next to the repository).
# Each band of a camera configuration holds its central wavelength (camera body), valid DN
# range, calibration gain and offset (calibration of the body at the exposure setting used),
# and the transmittance of the protective glass on site (installation).
import os
from pathlib import Path

import pam
from pam.config.settings import CameraConfig
from pam.radiometry.calibration import load_rsr

REPO_DIR = Path(pam.__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PAM_ZONGO_DATA", REPO_DIR.parent / "pam_workspace" / "dataset"))
SITE_DIR = DATA_DIR / "sites" / "zongo"

config_vis = CameraConfig.from_yaml(SITE_DIR / "installations" / "vis_2023.yaml")
config_nir = CameraConfig.from_yaml(SITE_DIR / "installations" / "nir_2023.yaml")

# Calibration of the six channels of both cameras
bands = {**config_vis.bands, **config_nir.bands}

# %%
# Relative spectral responses
# ---------------------------
# Measured at IPAG with the SHINE spectrogonioradiometer. Each curve is normalized by its
# area before integrating the incident irradiance over the channel.
from pam.visualization.radiometry import plot_calibration_lines, plot_rsr

rsr = {}
for config in (config_vis, config_nir):
    rsr.update(load_rsr(config.rsr_file, config.bands))

plot_rsr(rsr)

# %%
# Radiometric calibration
# -----------------------
# Linear fits ``L = gain * DN - offset`` derived from Spectralon panels. Solid lines show
# the valid DN range; pixels outside it are discarded.
plot_calibration_lines(bands)
