"""
Spectral albedo forward models for Photograph Albedo Mapping (PAM).

A forward model gives the spectral albedo of the surface for a set of physical
parameters (report §4.7). The model is interchangeable: any object implementing the
`SpectralAlbedoModel` interface can be used to build look-up tables. The current model
is a BioSNICAR emulator (a neural network trained on the BioSNICAR radiative transfer
model), which predicts thousands of spectra per second.

Emulators are read and evaluated here, in pure numpy: the biosnicar package is needed only
to build them (project `pam_emulator`), not to use them.
"""

# Standard library imports
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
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


@dataclass
class EmulatorNetwork:
    """
    BioSNICAR emulator read from its .npz file, evaluated without the biosnicar package.

    The file is the one written by `biosnicar.emulator.Emulator.save` (biosnicar-py commit
    `fe74eeef`): arrays `weights_<i>`, `biases_<i>` (one pair per layer), `pca_components`
    (n_pca, n_wavelengths), `pca_mean`, `input_min`, `input_max`, `flx_slr`, and a JSON
    string `metadata` (`param_names`, `bounds`, `fixed_overrides`...). The prediction
    repeats `Emulator.predict_batch` operation by operation (identical results, checked by
    `tests/test_inversion.py` when biosnicar is installed): inputs scaled to [0, 1] with
    the training bounds and clipped, ReLU network (linear last layer) giving PCA
    coefficients, spectrum reconstructed from the PCA and clipped to [0, 1]. If BioSNICAR
    changes its file format or its prediction, this class must follow.

    Attributes:
        weights (list of numpy.ndarray): Layer weights, (n_in, n_out) each.
        biases (list of numpy.ndarray): Layer biases, (n_out,) each.
        pca_components (numpy.ndarray): PCA basis, (n_pca, n_wavelengths).
        pca_mean (numpy.ndarray): Mean spectrum of the training set, (n_wavelengths,).
        input_min, input_max (numpy.ndarray): Training bounds of the inputs, (n_params,).
        flx_slr (numpy.ndarray): Solar flux of the first training spectrum (BioSNICAR
            `outputs.flx_slr`), kept for reference; pam weights the broadband albedo with
            the SBDART irradiance instead (`pam.inversion.broadband`).
        metadata (dict): Build metadata.
    """

    weights: list
    biases: list
    pca_components: np.ndarray
    pca_mean: np.ndarray
    input_min: np.ndarray
    input_max: np.ndarray
    flx_slr: np.ndarray
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_npz(cls, npz_file):
        """Reads an emulator .npz file (no pickled objects)."""
        with np.load(Path(npz_file), allow_pickle=False) as data:
            keys = set(data.files)
            required = {"pca_components", "pca_mean", "input_min", "input_max", "flx_slr",
                        "metadata", "weights_0", "biases_0"}
            if not required <= keys:
                raise ValueError(f"{npz_file} is not a BioSNICAR emulator file: missing "
                                 f"{sorted(required - keys)}")
            n_layers = 0
            while f"weights_{n_layers}" in keys:
                n_layers += 1
            network = cls(
                weights=[data[f"weights_{i}"] for i in range(n_layers)],
                biases=[data[f"biases_{i}"] for i in range(n_layers)],
                pca_components=data["pca_components"], pca_mean=data["pca_mean"],
                input_min=data["input_min"], input_max=data["input_max"],
                flx_slr=data["flx_slr"], metadata=json.loads(str(data["metadata"])))
        if len(network.param_names) != network.input_min.size:
            raise ValueError(f"{npz_file}: {len(network.param_names)} parameter names for "
                             f"{network.input_min.size} inputs")
        return network

    @property
    def param_names(self):
        """Input parameters, in the order of the network inputs."""
        return list(self.metadata["param_names"])

    @property
    def bounds(self):
        """Training bounds of the inputs, {name: (min, max)}."""
        return {name: tuple(self.metadata["bounds"][name]) for name in self.param_names}

    @property
    def built_in_params(self):
        """Parameters held constant when the emulator was trained (`fixed_overrides`)."""
        return dict(self.metadata.get("fixed_overrides", {}))

    def predict_batch(self, points):
        """
        Spectral albedo for N parameter sets.

        Args:
            points (numpy.ndarray): (N, n_params), columns in the `param_names` order.
                Values outside the training bounds are clamped to them, silently.

        Returns:
            numpy.ndarray: Spectral albedo in [0, 1], shape (N, n_wavelengths).
        """
        x = np.atleast_2d(points)
        x = (x - self.input_min) / (self.input_max - self.input_min + 1e-30)
        x = np.clip(x, 0.0, 1.0)
        for i, (weights, biases) in enumerate(zip(self.weights, self.biases)):
            x = x @ weights + biases
            if i < len(self.weights) - 1:
                x = np.maximum(x, 0)
        return np.clip(x @ self.pca_components + self.pca_mean, 0.0, 1.0)


class BioSNICAREmulator:
    """
    Spectral albedo from a BioSNICAR emulator.

    Parameters not varied by the caller are fixed once (e.g. no algae, direct beam). A fixed
    parameter is either an emulator input, held constant here, or a parameter the emulator
    was trained with at a constant value (BioSNICAR metadata `fixed_overrides`, e.g. `direct`
    in an emulator built for direct light only). The latter is checked, not passed: a
    different value is refused, since the emulator cannot represent it. The same
    configuration thus works with emulators that take a parameter as input or have it built in.

    The emulator is an `EmulatorNetwork` (read from a .npz file) or any object with the same
    `param_names`, `bounds` and `predict_batch`, such as a `biosnicar.emulator.Emulator`.

    Attributes:
        emulator (EmulatorNetwork): The loaded emulator.
        fixed_params (dict): Parameters held constant, as given (inputs and built-in).
        built_in_params (dict): Parameters fixed when the emulator was trained.
    """

    wavelengths = BIOSNICAR_WAVELENGTHS

    def __init__(self, emulator, fixed_params=None):
        self.emulator = emulator
        self.fixed_params = dict(fixed_params or {})
        metadata = getattr(emulator, "metadata", None) or getattr(emulator, "_metadata", {})
        self.built_in_params = dict(metadata.get("fixed_overrides", {}))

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
        """Loads a BioSNICAR emulator saved as .npz (see `EmulatorNetwork`)."""
        return cls(EmulatorNetwork.from_npz(npz_file), fixed_params)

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
