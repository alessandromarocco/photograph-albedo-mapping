"""
Spectral albedo forward models for Photograph Albedo Mapping (PAM).

A forward model gives the spectral albedo of the surface for a set of physical
parameters (report §4.7). The model is interchangeable: any object implementing the
`SpectralAlbedoModel` interface can be used to build look-up tables. The current model
is a BioSNICAR emulator (a neural network trained on the BioSNICAR radiative transfer
model), which predicts thousands of spectra per second.
"""

# Standard library imports
import warnings
from typing import Protocol

# Third-party library imports
import numpy as np

# BioSNICAR spectral grid: 480 bands of 10 nm, centred from 0.205 to 4.995 µm
BIOSNICAR_WAVELENGTHS = 0.205 + 0.01 * np.arange(480)


class SpectralAlbedoModel(Protocol):
    """Interface of a spectral albedo forward model."""

    wavelengths: np.ndarray       # (n_wavelengths,) in µm
    parameter_names: list         # Free parameters accepted by `spectra`

    def spectra(self, params):
        """
        Computes spectral albedos for N parameter sets.

        Args:
            params (dict): Parameter name -> 1D array of N values (or scalar, broadcast).

        Returns:
            numpy.ndarray: Spectral albedo, shape (N, n_wavelengths).
        """
        ...


class BioSNICAREmulator:
    """
    Spectral albedo from a BioSNICAR emulator.

    Parameters not varied by the caller are fixed once (e.g. no algae, direct beam).

    Attributes:
        emulator (biosnicar.emulator.Emulator): The loaded emulator.
        fixed_params (dict): Emulator parameters held constant.
    """

    wavelengths = BIOSNICAR_WAVELENGTHS

    def __init__(self, emulator, fixed_params=None):
        self.emulator = emulator
        self.fixed_params = dict(fixed_params or {})

        unknown = set(self.fixed_params) - set(emulator.param_names)
        if unknown:
            raise ValueError(f"Unknown emulator parameters: {sorted(unknown)}. "
                             f"Emulator parameters: {emulator.param_names}")

    @classmethod
    def from_file(cls, npz_file, fixed_params=None):
        """Loads a BioSNICAR emulator saved as .npz (requires the biosnicar package)."""
        from biosnicar.emulator import Emulator
        return cls(Emulator.load(str(npz_file)), fixed_params)

    @property
    def parameter_names(self):
        """Free parameters, in the emulator order."""
        return [name for name in self.emulator.param_names if name not in self.fixed_params]

    @property
    def bounds(self):
        """Training bounds of the emulator parameters, {name: (min, max)}."""
        return self.emulator.bounds

    def spectra(self, params):
        """
        Predicts spectral albedos; see `SpectralAlbedoModel.spectra`.

        The emulator silently clamps inputs to its training bounds, so a warning is raised
        here for any value outside them.
        """
        missing = set(self.parameter_names) - set(params)
        if missing:
            raise ValueError(f"Missing parameters: {sorted(missing)}")

        values = {**self.fixed_params, **params}
        columns = np.broadcast_arrays(*(np.atleast_1d(np.asarray(values[name], dtype=float))
                                        for name in self.emulator.param_names))
        points = np.column_stack(columns)

        for name, column in zip(self.emulator.param_names, columns):
            low, high = self.bounds[name]
            n_out = np.count_nonzero((column < low) | (column > high))
            if n_out:
                warnings.warn(
                    f"{n_out} value(s) of '{name}' outside the emulator training bounds "
                    f"[{low:g}, {high:g}] are clamped to the bounds.",
                    UserWarning,
                )

        return self.emulator.predict_batch(points)
