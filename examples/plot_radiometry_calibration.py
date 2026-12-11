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
# Camera and site files come from the Zongo example dataset, found by
# ``pam.datasets.zongo()``: set the ``PAM_ZONGO_DATA`` environment variable to its folder.
# Each band of a camera configuration holds its central wavelength (camera body), valid DN
# range, calibration gain and offset (calibration of the body at the exposure setting used),
# and the transmittance of the protective glass on site (installation).
import pam.datasets
from pam.config.settings import CameraConfig
from pam.radiometry.calibration import load_rsr

SITE_DIR = pam.datasets.zongo() / "sites" / "zongo"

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
