"""
Visualization tools for the spectral inversion.
"""

import numpy as np
import matplotlib.pyplot as plt


def plot_fitted_spectrum(wavelengths, spectrum, band_positions, observed, modelled=None,
                         reference_spectrum=None, title="Spectral inversion", xlim=(0.3, 1.2),
                         ax=None):
    """
    Plots a fitted spectral albedo with the camera channel albedos (report Fig. 6).

    Channel albedos are averages over each channel (weighted by its spectral response and
    the irradiance), so they are drawn at the channel effective wavelength with a horizontal
    bar showing the channel extent, and need not lie on the spectrum. The fit quality is
    the agreement between observed and modelled channel albedos.

    Args:
        wavelengths (array-like): Wavelengths of the spectra (µm).
        spectrum (array-like): Spectral albedo of the retrieved parameters.
        band_positions (dict): Band name -> (effective wavelength, extent start, extent end)
                               in µm (pam.inversion.bands.effective_wavelengths).
        observed (dict): Band name -> observed camera albedo.
        modelled (dict, optional): Band name -> modelled channel albedo of the fit.
        reference_spectrum (array-like, optional): Another spectrum to compare with
                                                   (e.g. the true spectrum of a synthetic test).
        title (str): Plot title.
        xlim (tuple): Wavelength range shown.
        ax (matplotlib.axes.Axes, optional): Axes to draw on.

    Returns:
        matplotlib.axes.Axes: The axes.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))

    ax.plot(wavelengths, spectrum, color='#1f77b4', linewidth=2, label="Fitted spectrum")
    if reference_spectrum is not None:
        ax.plot(wavelengths, reference_spectrum, color='gray', linestyle='--', linewidth=1.5,
                label="Reference spectrum")

    def positions(names):
        centre = np.array([band_positions[n][0] for n in names])
        extent = np.array([[c - band_positions[n][1], band_positions[n][2] - c]
                           for n, c in zip(names, centre)]).T
        return centre, extent

    names = list(observed)
    centre, extent = positions(names)
    ax.errorbar(centre, [observed[n] for n in names], xerr=extent, fmt='X', color='#d62728',
                markersize=9, elinewidth=1, capsize=3, label="Camera observation (channel extent)")
    if modelled is not None:
        names = list(modelled)
        centre, _ = positions(names)
        ax.plot(centre, [modelled[n] for n in names], 'o', markerfacecolor='none',
                markeredgecolor='black', markersize=10, linestyle='none',
                label="Modelled channel albedo")

    ax.set_xlim(*xlim)
    ax.set_xlabel("Wavelength (µm)")
    ax.set_ylabel("Spectral albedo")
    ax.set_title(title)
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    return ax
