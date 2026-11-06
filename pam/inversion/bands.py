"""
Camera band integration of spectral albedos for Photograph Albedo Mapping (PAM).

A camera channel does not measure the albedo at one wavelength: under the Lambertian
assumption, its albedo pi * L_c / E_c (report Eq. 4.4 and 4.8) is the spectral albedo
averaged over the channel, weighted by the relative spectral response S_c and by the
incident irradiance E:

alpha_c = Integral(alpha * E * S_c) / Integral(E * S_c)

Modelled spectra must be integrated the same way to be compared with the camera.
"""

# Third-party library imports
import numpy as np


def resample_irradiance(irradiance_wavelengths, irradiance, wavelengths):
    """
    Resamples an irradiance spectrum on another wavelength grid (0 outside its range).

    Args:
        irradiance_wavelengths (array-like): Wavelengths of the irradiance spectrum (µm).
        irradiance (array-like): Spectral irradiance (e.g. SBDART global irradiance).
        wavelengths (array-like): Target wavelength grid (µm), e.g. the forward model grid.

    Returns:
        numpy.ndarray: Irradiance on `wavelengths`.
    """
    return np.interp(wavelengths, irradiance_wavelengths, irradiance, left=0.0, right=0.0)


def effective_wavelengths(wavelengths, rsr, irradiance=None, level=0.5):
    """
    Effective wavelength and spectral extent of camera channels.

    A channel albedo is an average over the channel, not a value at one wavelength. The
    effective wavelength is the centroid of the weight E * S_c; the extent is where the
    weight exceeds `level` times its maximum. Broad channels (e.g. nir_blue, ~0.64-0.95 µm)
    have an effective wavelength far from their nominal peak.

    Args:
        wavelengths (array-like): Wavelength grid (µm).
        rsr (dict): Band name -> RSR interpolation function.
        irradiance (array-like, optional): Spectral irradiance on `wavelengths` (None: flat).
        level (float): Fraction of the maximum weight defining the extent.

    Returns:
        dict: Band name -> (effective wavelength, extent start, extent end), in µm.
    """
    wl = np.asarray(wavelengths, dtype=float)
    weight_e = np.ones_like(wl) if irradiance is None else np.asarray(irradiance, dtype=float)

    bands = {}
    for band_name, rsr_func in rsr.items():
        weight = weight_e * rsr_func(wl)
        inside = wl[weight >= level * weight.max()]
        bands[band_name] = (float(np.sum(weight * wl) / weight.sum()),
                            float(inside.min()), float(inside.max()))
    return bands


def band_albedo(spectra, wavelengths, rsr, irradiance=None):
    """
    Integrates spectral albedos over camera channels.

    Args:
        spectra (numpy.ndarray): Spectral albedo, shape (N, n_wavelengths) or (n_wavelengths,).
        wavelengths (array-like): Wavelengths of the spectra (µm), on a regular grid.
        rsr (dict): Band name -> RSR interpolation function of the wavelength in µm
                    (pam.radiometry.calibration.load_rsr).
        irradiance (array-like, optional): Incident spectral irradiance on `wavelengths`
                                           (see `resample_irradiance`). If None, the
                                           irradiance is assumed spectrally flat.

    Returns:
        dict: Band name -> channel albedo, shape (N,) (or scalar for a single spectrum).
    """
    spectra = np.asarray(spectra, dtype=float)
    wl = np.asarray(wavelengths, dtype=float)
    weight_e = np.ones_like(wl) if irradiance is None else np.asarray(irradiance, dtype=float)

    albedo = {}
    for band_name, rsr_func in rsr.items():
        weight = weight_e * rsr_func(wl)
        total = weight.sum()
        if total <= 0:
            raise ValueError(f"Band '{band_name}' has no response on the spectral grid.")
        # Regular grid: the wavelength step cancels between numerator and denominator
        albedo[band_name] = spectra @ weight / total

    return albedo
