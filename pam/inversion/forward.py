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

    Parameters not varied by the caller are fixed once (e.g. no algae, direct beam). A fixed
    parameter is either an emulator input, held constant here, or a parameter the emulator
    was trained with at a constant value (BioSNICAR metadata `fixed_overrides`, e.g. `direct`
    in an emulator built for direct light only). The latter is checked, not passed: a
    different value is refused, since the emulator cannot represent it. The same
    configuration thus works with emulators that take a parameter as input or have it built in.

    Attributes:
        emulator (biosnicar.emulator.Emulator): The loaded emulator.
        fixed_params (dict): Parameters held constant, as given (inputs and built-in).
        built_in_params (dict): Parameters fixed when the emulator was trained.
    """

    wavelengths = BIOSNICAR_WAVELENGTHS

    def __init__(self, emulator, fixed_params=None):
        self.emulator = emulator
        self.fixed_params = dict(fixed_params or {})
        self.built_in_params = dict(getattr(emulator, "_metadata", {}).get("fixed_overrides", {}))

        inputs = set(emulator.param_names)
        unknown = set(self.fixed_params) - inputs - set(self.built_in_params)
        if unknown:
            raise ValueError(f"Unknown emulator parameters: {sorted(unknown)}. "
                             f"Emulator parameters: {emulator.param_names}, built in: "
                             f"{self.built_in_params}")

        conflicts = {name: (value, self.built_in_params[name])
                     for name, value in self.fixed_params.items()
                     if name not in inputs and name in self.built_in_params
                     and not np.isclose(float(value), float(self.built_in_params[name]))}
        if conflicts:
            raise ValueError("Fixed parameters differ from the values the emulator was trained "
                             "with (given, built in): " + ", ".join(
                                 f"{name}={given} vs {built}"
                                 for name, (given, built) in conflicts.items()))

        # Values passed to the emulator network
        self._fixed_inputs = {name: value for name, value in self.fixed_params.items()
                              if name in inputs}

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

        values = {**self._fixed_inputs, **params}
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
