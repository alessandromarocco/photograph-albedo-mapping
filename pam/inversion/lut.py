"""
Spectral look-up tables (LUT) for Photograph Albedo Mapping (PAM).

A LUT tabulates the camera channel albedos of a forward model over a regular grid of
physical parameters (report §4.7). Spectra are integrated over the camera channels while
the table is built, then discarded: the full spectrum of a retrieved parameter set is
recomputed by the forward model when needed.
"""

# Standard library imports
import itertools
import json
from dataclasses import dataclass, field

# Third-party library imports
import numpy as np
import pandas as pd

# Local application imports
from pam.inversion.bands import band_albedo


@dataclass(frozen=True)
class SpectralLUT:
    """
    Look-up table of camera channel albedos.

    Attributes:
        params (dict): Parameter name -> 1D array, one value per table row.
        band_albedo (dict): Band name -> 1D array of channel albedos, one value per row.
        metadata (dict): Provenance (forward model, fixed parameters, band integration...).
    """
    params: dict
    band_albedo: dict
    metadata: dict = field(default_factory=dict)

    @property
    def size(self):
        """Number of table rows."""
        return len(next(iter(self.params.values())))


def parameter_grid(ranges):
    """
    Builds the regular grid of all parameter combinations.

    Args:
        ranges (dict): Parameter name -> (min, max, number of values); a single value
                       (number of values = 1) uses `min`.

    Returns:
        dict: Parameter name -> 1D array over all combinations (the last parameter
              varies fastest).
    """
    axes = {name: np.linspace(low, high, int(n)) for name, (low, high, n) in ranges.items()}
    combinations = np.array(list(itertools.product(*axes.values())), dtype=float)
    return {name: combinations[:, i] for i, name in enumerate(axes)}


def build_lut(model, grid, rsr, irradiance=None, chunk_size=50000, metadata=None):
    """
    Builds a LUT of camera channel albedos from a forward model.

    Args:
        model (SpectralAlbedoModel): Forward model (e.g. BioSNICAREmulator).
        grid (dict): Parameter name -> 1D array of values per row (`parameter_grid`).
        rsr (dict): Band name -> RSR interpolation function (pam.radiometry.calibration.load_rsr).
        irradiance (array-like, optional): Spectral irradiance on `model.wavelengths`
                                           weighting the band integration (None: flat).
        chunk_size (int): Number of spectra computed at once, to limit memory use.
        metadata (dict, optional): Extra provenance information stored with the table.

    Returns:
        SpectralLUT: The table.
    """
    n_rows = len(next(iter(grid.values())))
    bands = {name: np.empty(n_rows) for name in rsr}

    for start in range(0, n_rows, chunk_size):
        stop = min(start + chunk_size, n_rows)
        spectra = model.spectra({name: values[start:stop] for name, values in grid.items()})
        for name, values in band_albedo(spectra, model.wavelengths, rsr, irradiance).items():
            bands[name][start:stop] = values

    info = {
        "forward_model": type(model).__name__,
        "fixed_params": getattr(model, "fixed_params", {}),
        "band_integration": "rsr_irradiance_weighted" if irradiance is not None else "rsr_flat",
        **(metadata or {}),
    }
    return SpectralLUT(params=dict(grid), band_albedo=bands, metadata=info)


def select_rows(lut, name, value):
    """
    Extracts the rows of a LUT where a parameter takes its tabulated value closest to `value`.

    Used to slice a multi-SZA table (e.g. the former LUT) at the solar zenith of an image.

    Args:
        lut (SpectralLUT): The table.
        name (str): Parameter name (e.g. 'solzen').
        value (float): Target value.

    Returns:
        SpectralLUT: The sub-table, with the selected value in its metadata.
    """
    column = lut.params[name]
    tabulated = np.unique(column)
    closest = tabulated[np.argmin(np.abs(tabulated - value))]
    rows = column == closest

    return SpectralLUT(
        params={key: values[rows] for key, values in lut.params.items()},
        band_albedo={key: values[rows] for key, values in lut.band_albedo.items()},
        metadata={**lut.metadata, f"selected_{name}": float(closest)},
    )


def save_lut(lut, filename):
    """Saves a LUT as a compressed .npz file."""
    arrays = {f"param:{name}": values for name, values in lut.params.items()}
    arrays.update({f"band:{name}": values for name, values in lut.band_albedo.items()})
    np.savez_compressed(filename, metadata=json.dumps(lut.metadata), **arrays)


def load_lut(filename):
    """Loads a LUT saved with `save_lut`."""
    with np.load(filename) as data:
        params = {key[6:]: data[key] for key in data.files if key.startswith("param:")}
        bands = {key[5:]: data[key] for key in data.files if key.startswith("band:")}
        metadata = json.loads(str(data["metadata"]))
    return SpectralLUT(params=params, band_albedo=bands, metadata=metadata)


# Columns of the LUT CSV written by the former processing chain (report §4.7)
LEGACY_PARAM_COLUMNS = {"RDS": "rds", "Rho": "rho", "BC": "black_carbon", "Dust": "dust",
                        "SZA": "solzen"}
LEGACY_BAND_COLUMNS = {"w1_046": "vis_blue", "w2_053": "vis_green", "w3_060": "vis_red",
                       "w4_072": "nir_blue", "w5_076": "nir_green", "w6_081": "nir_red"}


def load_legacy_lut(csv_file):
    """
    Loads a LUT CSV of the former processing chain (master_platform_lut.csv).

    Its channel albedos are the spectra sampled at the channel central wavelengths (no
    band integration), and its broadband albedo is weighted by the emulator's fixed solar
    spectrum; it is kept for regression tests against former results.

    Returns:
        SpectralLUT: The table; the former broadband albedo is the 'bba' parameter.
    """
    table = pd.read_csv(csv_file)
    params = {new: table[old].to_numpy(dtype=float) for old, new in LEGACY_PARAM_COLUMNS.items()}
    params["bba"] = table["BBA"].to_numpy(dtype=float)
    bands = {new: table[old].to_numpy(dtype=float) for old, new in LEGACY_BAND_COLUMNS.items()}
    return SpectralLUT(params=params, band_albedo=bands,
                       metadata={"source": "legacy_csv", "band_integration": "point_sampling"})
