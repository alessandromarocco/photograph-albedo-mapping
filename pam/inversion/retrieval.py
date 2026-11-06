"""
Spectral inversion of camera albedos for Photograph Albedo Mapping (PAM).

Retrieves, for each pixel, the physical parameters whose modelled channel albedos best
match the camera spectral albedos (report §4.7). The inversion strategy is
interchangeable: any object implementing the `SpectralInversion` interface can be used.
The current strategy is a nearest-neighbour search (KD-tree) in a look-up table.
"""

# Standard library imports
from dataclasses import dataclass
from typing import Protocol

# Third-party library imports
import numpy as np
from scipy.spatial import cKDTree

# Local application imports
from pam.inversion.lut import build_lut, parameter_grid


@dataclass(frozen=True)
class InversionResult:
    """
    Per-pixel result of a spectral inversion.

    Attributes:
        params (dict): Parameter name -> map of retrieved values (NaN where not inverted).
        rmse (numpy.ndarray): Root mean square difference between observed and modelled
                              channel albedos over the inversion bands (NaN where not inverted).
        lut_index (numpy.ndarray): Index of the matched LUT row (-1 where not inverted).
        bands (tuple): Bands used in the inversion.
    """
    params: dict
    rmse: np.ndarray
    lut_index: np.ndarray
    bands: tuple

    @property
    def inverted(self):
        """Boolean map of the inverted pixels."""
        return self.lut_index >= 0


class SpectralInversion(Protocol):
    """Interface of a spectral inversion strategy."""

    def invert(self, albedo):
        """
        Retrieves physical parameters from camera spectral albedos.

        Args:
            albedo (dict): Band name -> spectral albedo map (after anisotropy correction).

        Returns:
            InversionResult: Retrieved parameters for each pixel.
        """
        ...


def valid_spectra(spectra):
    """
    Pixels usable for the inversion: all bands finite and within ]0, 1].

    Args:
        spectra (numpy.ndarray): Channel albedos, shape (n_pixels, n_bands).

    Returns:
        numpy.ndarray: Boolean mask, shape (n_pixels,).
    """
    with np.errstate(invalid='ignore'):
        return np.all(np.isfinite(spectra) & (spectra > 0.0) & (spectra <= 1.0), axis=1)


class LUTInversion:
    """
    Nearest-neighbour inversion in a look-up table.

    The KD-tree is built once on the table and reused for every image with the same solar
    geometry. Bands can be weighted by their uncertainty: each band is divided by its
    uncertainty before the search, so that noisy bands count less.

    Attributes:
        lut (SpectralLUT): The look-up table.
        bands (tuple): Bands used in the inversion.
        band_uncertainty (numpy.ndarray): Uncertainty of each band (1 = unweighted).
    """

    def __init__(self, lut, bands, band_uncertainty=None):
        missing = set(bands) - set(lut.band_albedo)
        if missing:
            raise ValueError(f"Bands missing from the LUT: {sorted(missing)}")

        self.lut = lut
        self.bands = tuple(bands)
        self.band_uncertainty = np.ones(len(self.bands)) if band_uncertainty is None else \
            np.array([band_uncertainty[band] for band in self.bands], dtype=float)

        self._lut_spectra = np.column_stack([lut.band_albedo[band] for band in self.bands])
        self._tree = cKDTree(self._lut_spectra / self.band_uncertainty)

    def invert(self, albedo):
        """Retrieves the parameters of the closest LUT row; see `SpectralInversion.invert`."""
        shape = np.shape(albedo[self.bands[0]])
        spectra = np.column_stack([np.ravel(albedo[band]) for band in self.bands])
        valid = valid_spectra(spectra)

        _, index = self._tree.query(spectra[valid] / self.band_uncertainty, k=1)

        lut_index = np.full(spectra.shape[0], -1)
        lut_index[valid] = index

        rmse = np.full(spectra.shape[0], np.nan)
        rmse[valid] = np.sqrt(np.mean((spectra[valid] - self._lut_spectra[index])**2, axis=1))

        params = {}
        for name, values in self.lut.params.items():
            flat = np.full(spectra.shape[0], np.nan)
            flat[valid] = values[index]
            params[name] = flat.reshape(shape)

        return InversionResult(params=params, rmse=rmse.reshape(shape),
                               lut_index=lut_index.reshape(shape), bands=self.bands)


def build_image_lut(model, config, rsr, sun_zenith, irradiance=None):
    """
    Builds the LUT of one image, at its exact solar zenith angle.

    Args:
        model (SpectralAlbedoModel): Forward model with a 'solzen' parameter.
        config (InversionConfig): Parameter grid.
        rsr (dict): Band name -> RSR interpolation function.
        sun_zenith (float): Solar zenith angle of the image, in degrees.
        irradiance (array-like, optional): Spectral irradiance on `model.wavelengths`.

    Returns:
        SpectralLUT: The table, with 'solzen' constant.
    """
    grid = parameter_grid({**config.grid, 'solzen': (sun_zenith, sun_zenith, 1)})
    return build_lut(model, grid, rsr, irradiance, metadata={'solzen': float(sun_zenith)})
