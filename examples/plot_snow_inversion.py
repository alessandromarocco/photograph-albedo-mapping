"""
Spectral inversion of snow
==========================

Snow is inverted like glacier ice (see :ref:`sphx_glr_auto_examples_plot_spectral_inversion.py`),
with its own BioSNICAR emulator and parameter grid: the optical parameter is the radius of the
snow grains instead of that of the air bubbles in ice.

This example inverts a synthetic camera observation of snow at Zongo, under a clear sky, then
shows what happens when the surface type is wrong. It requires SBDART and the camera files and
atmosphere of the Zongo example dataset; the BioSNICAR emulators come with ``pam``.

.. note::
   The generic emulators of ``pam/data/inversion/emulators/`` cover wide parameter ranges. To process your own
   data, build an emulator suited to your site with the ``pam_emulator`` project.
"""

# %%
# Emulators, parameter grids and camera channels
# ----------------------------------------------
# LUT grids and emulators are generic data of ``pam`` (``pam.data``).
# The Zongo example dataset is the folder given by the ``PAM_ZONGO_DATA`` environment
# variable (by default ``pam_workspace/dataset`` next to the repository).
import os
from pathlib import Path

import pam.data
from pam.config.settings import CameraConfig, InversionConfig
from pam.inversion.forward import BioSNICAREmulator
from pam.radiometry.calibration import load_rsr

REPO_DIR = Path(pam.__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PAM_ZONGO_DATA", REPO_DIR.parent / "pam_workspace" / "dataset"))
SITE_DIR = DATA_DIR / "sites" / "zongo"
INVERSION_DIR = pam.data.path("inversion")

configs, models = {}, {}
for surface, emulator in (("snow", "snow_generic"), ("ice", "glacier_ice_generic")):
    configs[surface] = InversionConfig.from_yaml(INVERSION_DIR / f"{surface}_lut.yaml")
    models[surface] = BioSNICAREmulator.from_file(
        INVERSION_DIR / "emulators" / f"{emulator}.npz", configs[surface].fixed_params)
    print(f"{surface}: free parameters {models[surface].parameter_names}")

rsr = {}
for camera in ("vis", "nir"):
    camera_config = CameraConfig.from_yaml(SITE_DIR / "installations" / f"{camera}_2023.yaml")
    rsr.update(load_rsr(camera_config.rsr_file, camera_config.bands))

# %%
# Look-up tables of the image
# ---------------------------
# Both tables are built at the solar zenith of the image, weighted by the clear-sky
# irradiance at 5100 m.
from datetime import datetime, timezone

from pam.config.settings import AtmosphereConfig
from pam.geometry.solar import solar_position
from pam.inversion.bands import resample_irradiance
from pam.inversion.retrieval import LUTInversion, build_image_lut
from pam.radiometry.atmosphere import SBDARTModel

LAT, LON, ELEVATION = -16.27, -68.14, 5100.0
time_utc = datetime(2023, 6, 21, 16, 34, tzinfo=timezone.utc)
sun = solar_position(time_utc, LAT, LON)

atmosphere = AtmosphereConfig.from_yaml(SITE_DIR / "atmosphere.yml")
irr_wavelengths, e_dir, e_dif = SBDARTModel(atmosphere).spectrum(ELEVATION, time_utc, LAT, LON)
e_global = e_dir + e_dif

wavelengths = models["snow"].wavelengths
irradiance = resample_irradiance(irr_wavelengths, e_global, wavelengths)
luts = {surface: build_image_lut(models[surface], configs[surface], rsr, sun.zenith, irradiance)
        for surface in models}
for surface, lut in luts.items():
    print(f"{surface} LUT at {sun.zenith:.1f}°: {lut.size} parameter combinations")

# %%
# Synthetic camera observation
# ----------------------------
# The channel albedos of a known snow state, with a small noise, play the role of one pixel.
import numpy as np

from pam.inversion.bands import band_albedo

truth = {"rds": 400.0, "black_carbon": 40.0, "dust": 8000.0, "solzen": sun.zenith}
true_spectrum = models["snow"].spectra(truth)[0]
rng = np.random.default_rng(0)
observed = {name: np.array([[value[0] + rng.normal(0.0, 0.003)]])
            for name, value in band_albedo(true_spectrum[None, :], wavelengths, rsr,
                                           irradiance).items()}

# %%
# Inversion as snow and as ice
# ----------------------------
# The same pixel is inverted with both tables. The channel RMSE tells how well each surface
# type explains the observation.
from pam.inversion.broadband import broadband_albedo, lut_row_spectra

true_bba = (np.sum(np.interp(irr_wavelengths, wavelengths, true_spectrum) * e_global)
            / e_global.sum())
results, bba = {}, {}
for surface, lut in luts.items():
    results[surface] = LUTInversion(lut, list(rsr)).invert(observed)
    bba[surface] = broadband_albedo(models[surface], lut, results[surface], irr_wavelengths,
                                    e_global)[0, 0]
    print(f"As {surface:4s}: channel RMSE {results[surface].rmse[0, 0]:.4f}, "
          f"BBA {bba[surface]:.3f} (true {true_bba:.3f})")

for name in ("rds", "black_carbon", "dust"):
    print(f"{name:13s} true {truth[name]:8.1f}   "
          f"retrieved {results['snow'].params[name][0, 0]:8.1f}")

# %%
# Fitted spectra
# --------------
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
ax.plot(wavelengths, true_spectrum, color="0.6", lw=4, label="True snow spectrum")
for surface, style in (("snow", "-"), ("ice", "--")):
    row = results[surface].lut_index[0, 0]
    ax.plot(wavelengths, lut_row_spectra(models[surface], luts[surface], [row])[0], style,
            label=f"Best {surface} match (BBA {bba[surface]:.3f})")
ax.axvspan(0.4, 0.95, color="0.93", zorder=0, label="Seen by the cameras")
ax.set(xlim=(0.3, 2.5), ylim=(0, 1), xlabel="Wavelength (µm)", ylabel="Albedo",
       title="One snow pixel inverted as snow and as ice")
ax.legend()
plt.show()
