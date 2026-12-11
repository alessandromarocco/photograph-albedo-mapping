"""
Radiometric calibration module for Photograph Albedo Mapping (PAM).

Converts camera digital numbers (DN) into radiance (report §4.4), integrates the incident
spectral irradiance over each channel's relative spectral response (RSR, Eq. 4.4) and
computes the spectral albedo under the Lambertian assumption (Eq. 4.8).
"""

# Third-party library imports
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d


def load_rsr(rsr_file, band_names):
    """
    Loads the relative spectral response (RSR) curves of a camera.

    Each curve is normalized by its area and returned as an interpolation function of the
    wavelength (µm), equal to 0 outside the measured range.

    Args:
        rsr_file (str or Path): CSV file with a 'wavelength' column (µm) and one column per
                                channel, named after the band ('vis_blue') or the Bayer
                                channel only ('blue'). Lines starting with '#' are
                                comments.
        band_names (iterable of str): Band names to load (e.g. the keys of `CameraConfig.bands`).

    Returns:
        dict: Band name -> scipy interp1d function of the normalized RSR.
    """
    rsr_df = pd.read_csv(rsr_file, comment='#')
    rsr = {}

    for band_name in band_names:
        # The CSV column is either the full band name or only its channel ('vis_blue' -> 'blue')
        csv_col = band_name if band_name in rsr_df.columns else band_name.split('_')[-1]

        area = np.trapezoid(rsr_df[csv_col], rsr_df['wavelength'])
        rsr[band_name] = interp1d(
            rsr_df['wavelength'], rsr_df[csv_col] / area, bounds_error=False, fill_value=0.0
        )

    return rsr


def convolve_irradiance(e_global, wavelengths, rsr):
    """
    Integrates the spectral irradiance over each channel's RSR (report Eq. 4.4):

    E_c = Integral(E * S_c) / Integral(S_c)

    Args:
        e_global (numpy.ndarray): Topographically corrected global spectral irradiance,
                                  shape (rows, cols, wavelengths).
        wavelengths (array-like): Wavelengths (µm) of the last axis of `e_global`.
        rsr (dict): Band name -> RSR interpolation function, as returned by `load_rsr`.

    Returns:
        dict: Band name -> channel-integrated irradiance, shape (rows, cols).
    """
    wl = np.asarray(wavelengths, dtype=float)
    e_bands = {}

    for band_name, rsr_func in rsr.items():
        # Shape (wavelengths,): broadcasts on the last axis of the irradiance map
        rsr_vals = rsr_func(wl)
        num = np.trapezoid(e_global * rsr_vals, wl, axis=-1)
        den = np.trapezoid(rsr_vals, wl)
        e_bands[band_name] = num / den

    return e_bands


def dn_to_radiance(dn, band):
    """
    Converts digital numbers into surface radiance (report Eq. 4.5).

    L = (gain * DN - offset) / transmittance

    The calibration is linear and only valid within the DN range of the calibration:
    pixels outside ]min_val, max_val[ are set to NaN.

    The Spectralon panels are photographed without glass, so gain * DN - offset is the radiance
    reaching the lens. On site, the protective glass of the camera box has attenuated it
    (L_lens = transmittance * L_surface): dividing gives the radiance of the surface.

    Args:
        dn (numpy.ndarray): Digital numbers of one channel.
        band (BandConfig): Calibration of the channel (gain, offset, min_val, max_val,
                           transmitivity).

    Returns:
        numpy.ndarray: Radiance (W m-2 sr-1 µm-1), NaN outside the valid DN range.
    """
    if None in (band.gain, band.offset, band.min_val, band.max_val):
        raise ValueError("The band has no radiometric calibration (gain, offset, min_val, "
                         "max_val): give a `calibration` file in the camera installation.")

    dn = np.asarray(dn, dtype=float)
    radiance = band.gain * dn - band.offset

    valid = (dn > band.min_val) & (dn < band.max_val)
    radiance[~valid] = np.nan

    return radiance / band.transmitivity


def lambertian_albedo(radiance, e_band):
    """
    Spectral albedo under the Lambertian assumption (report Eq. 4.8):

    alpha_c,Lamb = pi * L_c / E_c,topo

    Args:
        radiance (numpy.ndarray): Channel radiance, from `dn_to_radiance`.
        e_band (numpy.ndarray): Channel-integrated incident irradiance, from
                                `convolve_irradiance`.

    Returns:
        numpy.ndarray: Lambertian spectral albedo of the channel.
    """
    return np.pi * radiance / e_band
