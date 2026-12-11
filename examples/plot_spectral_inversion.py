"""
Spectral inversion and broadband albedo
=======================================

The six camera channels give a coarse spectral albedo. A look-up table of BioSNICAR
spectra, integrated over the camera spectral responses, is searched for the closest match
(report §4.7). The full spectrum of the match is then integrated over the incident solar
irradiance to obtain the broadband albedo (BBA, report Eq. 2.4).

This example inverts a synthetic camera observation of glacier ice at Zongo, under a clear
sky. It requires SBDART and the camera files and atmosphere of the Zongo example dataset; the
BioSNICAR emulator comes with ``pam``.

.. note::
   The generic emulators of ``pam/data/inversion/emulators/`` cover wide parameter ranges. To process your own
   data, build an emulator suited to your site with the ``pam_emulator`` project.
"""

# %%
# Data location
# -------------
# LUT grid and emulator are generic data of ``pam`` (``pam.data``).
# The Zongo example dataset is the folder given by the ``PAM_ZONGO_DATA`` environment
# variable (by default ``pam_workspace/dataset`` next to the repository).
import os
from pathlib import Path

import pam.data

REPO_DIR = Path(pam.__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PAM_ZONGO_DATA", REPO_DIR.parent / "pam_workspace" / "dataset"))
SITE_DIR = DATA_DIR / "sites" / "zongo"
INVERSION_DIR = pam.data.path("inversion")
EMULATOR_FILE = INVERSION_DIR / "emulators" / "glacier_ice_generic.npz"

# %%
# Forward model, camera channels and parameter grid
# -------------------------------------------------
from pam.config.settings import CameraConfig, InversionConfig
from pam.inversion.forward import BioSNICAREmulator
from pam.radiometry.calibration import load_rsr

config = InversionConfig.from_yaml(INVERSION_DIR / "ice_lut.yaml")
model = BioSNICAREmulator.from_file(EMULATOR_FILE, config.fixed_params)
print("Free parameters:", model.parameter_names)

rsr = {}
for camera in ("vis", "nir"):
    camera_config = CameraConfig.from_yaml(SITE_DIR / "installations" / f"{camera}_2023.yaml")
    rsr.update(load_rsr(camera_config.rsr_file, camera_config.bands))

# %%
# Incident irradiance at the image time
# -------------------------------------
# Clear-sky global irradiance on flat terrain at 5100 m (SAMA weather station), at solar
# noon of the austral winter solstice. It weights both the camera channels of the LUT and
# the broadband albedo.
from datetime import datetime, timezone

from pam.config.settings import AtmosphereConfig
from pam.geometry.solar import solar_position
from pam.inversion.bands import resample_irradiance
from pam.radiometry.atmosphere import SBDARTModel

LAT, LON, ELEVATION = -16.27, -68.14, 5100.0
time_utc = datetime(2023, 6, 21, 16, 34, tzinfo=timezone.utc)
sun = solar_position(time_utc, LAT, LON)
print(f"Solar zenith: {sun.zenith:.1f}°")

atmosphere = AtmosphereConfig.from_yaml(SITE_DIR / "atmosphere.yml")
irr_wavelengths, e_dir, e_dif = SBDARTModel(atmosphere).spectrum(ELEVATION, time_utc, LAT, LON)
e_global = e_dir + e_dif

# %%
# Look-up table of the image
# --------------------------
# The table is built at the exact solar zenith of the image, with the camera channels
# integrated over their spectral responses weighted by the irradiance.
from pam.inversion.retrieval import build_image_lut

irradiance_model_grid = resample_irradiance(irr_wavelengths, e_global, model.wavelengths)
lut = build_image_lut(model, config, rsr, sun.zenith, irradiance_model_grid)
print(f"LUT: {lut.size} parameter combinations")

# %%
# Synthetic camera observation
# ----------------------------
# The channel albedos of a known ice state, with a small noise, play the role of one pixel.
import numpy as np

from pam.inversion.bands import band_albedo

truth = {'rds': 1500.0, 'rho': 880.0, 'black_carbon': 700.0, 'dust': 3000.0, 'solzen': sun.zenith}
true_spectrum = model.spectra(truth)[0]
rng = np.random.default_rng(0)
observed = {name: np.array([[value[0] + rng.normal(0.0, 0.003)]])
            for name, value in band_albedo(true_spectrum[None, :], model.wavelengths, rsr,
                                           irradiance_model_grid).items()}

# %%
# Inversion
# ---------
# Nearest neighbour in the table, using the six camera channels.
from pam.inversion.retrieval import LUTInversion

result = LUTInversion(lut, list(rsr)).invert(observed)

for name in ('rds', 'rho', 'black_carbon', 'dust'):
    print(f"{name:13s} true {truth[name]:8.1f}   retrieved {result.params[name][0, 0]:8.1f}")
print(f"Channel RMSE: {result.rmse[0, 0]:.4f}")

# %%
# Several ice states give almost the same six channel albedos, so the retrieved parameters
# can differ from the true ones while fitting the observation well: they are fit
# parameters, not measurements. The broadband albedo is much better constrained.

# %%
# Broadband albedo
# ----------------
# The full spectrum of the match is recomputed and integrated over the local irradiance.
from pam.inversion.broadband import broadband_albedo, lut_row_spectra

bba = broadband_albedo(model, lut, result, irr_wavelengths, e_global)
true_bba = np.sum(np.interp(irr_wavelengths, model.wavelengths, true_spectrum) * e_global) / e_global.sum()
fitted_spectrum = lut_row_spectra(model, lut, [result.lut_index[0, 0]])[0]
emulator_bba = np.sum(fitted_spectrum * model.emulator.flx_slr) / model.emulator.flx_slr.sum()

print(f"BBA (local irradiance): retrieved {bba[0, 0]:.3f}, true {true_bba:.3f}")
print(f"BBA with the emulator's fixed solar spectrum (former method): {emulator_bba:.3f}")

# %%
# Fitted spectrum
# ---------------
# A channel albedo is the spectral albedo averaged over the channel, weighted by its
# spectral response and the irradiance. It is drawn at the channel effective wavelength,
# with a bar showing the channel extent: broad NIR channels average a steep part of the
# spectrum, so their values need not lie on the curve. The fit is judged by the agreement
# between observed (crosses) and modelled (circles) channel albedos.
import matplotlib.pyplot as plt

from pam.inversion.bands import effective_wavelengths
from pam.visualization.inversion import plot_fitted_spectrum

band_positions = effective_wavelengths(model.wavelengths, rsr, irradiance_model_grid)
for name, (centre, start, end) in band_positions.items():
    print(f"{name:9s} effective wavelength {centre:.3f} µm, extent {start:.3f}-{end:.3f} µm")

row = result.lut_index[0, 0]
plot_fitted_spectrum(
    model.wavelengths, fitted_spectrum, band_positions,
    observed={name: observed[name][0, 0] for name in observed},
    modelled={name: lut.band_albedo[name][row] for name in result.bands},
    reference_spectrum=true_spectrum,
    title=f"Retrieved ice state (BBA = {bba[0, 0]:.3f}, RMSE = {result.rmse[0, 0]:.4f})",
)
plt.show()
