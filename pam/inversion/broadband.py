"""
Broadband albedo from the spectral inversion for Photograph Albedo Mapping (PAM).

The forward model recomputes the full spectral albedo of each retrieved parameter set,
which is then integrated over the incident spectral irradiance (report Eq. 2.4):

BBA = Integral(alpha * E) / Integral(E)

The irradiance is the local one computed by the processing chain (e.g. SBDART), not the
fixed solar spectrum stored in a BioSNICAR emulator: the latter overestimates the BBA of
Zongo ice by ~0.01-0.03. The BBA is integrated over the irradiance spectral range
(SBDART: 0.28-2.8 µm), which matches the CNR1 pyranometer range (0.305-2.8 µm).
"""

# Third-party library imports
import numpy as np


def lut_row_spectra(model, lut, rows):
    """
    Recomputes the full spectral albedo of LUT rows with the forward model.

    Args:
        model (SpectralAlbedoModel): Forward model used to build the LUT.
        lut (SpectralLUT): The look-up table.
        rows (array-like): Indices of the LUT rows.

    Returns:
        numpy.ndarray: Spectral albedo on `model.wavelengths`, shape (len(rows), n_wavelengths).
    """
    rows = np.asarray(rows, dtype=int)
    # Table columns that are not model parameters (e.g. a stored 'bba') are ignored
    params = {name: lut.params[name][rows] for name in model.parameter_names}
    return model.spectra(params)


def broadband_albedo(model, lut, result, wavelengths, irradiance):
    """
    Broadband albedo of each inverted pixel (report Eq. 2.4).

    Args:
        model (SpectralAlbedoModel): Forward model used to build the LUT.
        lut (SpectralLUT): The look-up table of the inversion.
        result (InversionResult): Inversion result (matched LUT rows).
        wavelengths (array-like): Wavelengths of the irradiance (µm).
        irradiance (numpy.ndarray): Incident spectral irradiance, either:
            (a) one spectrum per pixel, shape result map shape + (n_wavelengths,), e.g. the
                topographically corrected global irradiance (`compute_global_irradiance`);
            (b) a single spectrum, shape (n_wavelengths,), e.g. the flat-terrain irradiance
                at a reference elevation (as seen by a horizontal pyranometer).

    Returns:
        numpy.ndarray: Broadband albedo map, NaN where the pixel was not inverted.
    """
    wavelengths = np.asarray(wavelengths, dtype=float)
    irradiance = np.asarray(irradiance, dtype=float)
    shape = result.lut_index.shape
    index = result.lut_index.ravel()
    inverted = index >= 0

    bba = np.full(index.size, np.nan)
    if not np.any(inverted):
        return bba.reshape(shape)

    # Spectra are computed once per distinct LUT row, then resampled on the irradiance grid
    rows, pixel_row = np.unique(index[inverted], return_inverse=True)
    spectra = lut_row_spectra(model, lut, rows)
    spectra = np.array([np.interp(wavelengths, model.wavelengths, s) for s in spectra])

    if irradiance.ndim == 1:
        row_bba = spectra @ irradiance / irradiance.sum()
        bba[inverted] = row_bba[pixel_row]
    else:
        if irradiance.shape[:-1] != shape:
            raise ValueError(f"Irradiance map shape {irradiance.shape[:-1]} does not match "
                             f"the result shape {shape}.")
        e_pixels = irradiance.reshape(-1, irradiance.shape[-1])[inverted]
        bba[inverted] = (np.sum(spectra[pixel_row] * e_pixels, axis=1)
                         / np.sum(e_pixels, axis=1))

    return bba.reshape(shape)
