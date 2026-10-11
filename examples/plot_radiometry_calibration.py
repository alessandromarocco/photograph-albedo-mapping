import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pam.radiometry.calibration import RadiometricConverter
from pam.config.settings import CameraConfig

from pam.visualization.radiometry import plot_calibration_lines, plot_rsr


# Initialize the calibrator and feed it the camera configurations
calibrator = RadiometricConverter()
settingsf_vis = "data/camsettings_vis.yaml"
config_vis = CameraConfig.from_yaml(settingsf_vis)
settingsf_nir = "data/camsettings_nir.yaml"
config_nir = CameraConfig.from_yaml(settingsf_nir)

calibrator.add_camera_calibration(config_vis)
calibrator.add_camera_calibration(config_nir)

# Generate the plots
plot_rsr(calibrator)
plot_calibration_lines(calibrator)