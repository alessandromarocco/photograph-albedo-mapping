"""
Generic reference data shipped with `pam`, valid for any site and camera.

- `anisotropy/`: anisotropy coefficients of Ren et al. (2021);
- `inversion/`: LUT parameter grids (`ice_lut.yaml`, `snow_lut.yaml`) and generic BioSNICAR
  emulators (`emulators/`, see its README);
- `templates/`: commented configuration files to copy and fill in. Their `<...>` values are
  refused by the loaders.

Instrument, site and calibration files of real cameras are not part of `pam`.
"""

# Standard library imports
from importlib.resources import files
from pathlib import Path


def path(*parts):
    """
    Path of a file (or folder) of the `pam` data.

    Args:
        *parts (str): Path inside the data folder, e.g. 'inversion', 'ice_lut.yaml'.

    Returns:
        Path: The path.
    """
    return Path(str(files(__name__).joinpath(*parts)))
