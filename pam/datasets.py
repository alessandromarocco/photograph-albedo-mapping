"""
Example datasets of `pam`: camera and site files of real installations, kept outside the
package (instrument files, calibrations, camera installations, DEM, photographs).

Each dataset is a folder whose files refer to each other by relative paths, with a
`dataset.yaml` at its root giving its name and version. The folder is found through an
environment variable, or given explicitly. A Zenodo publication is planned: the datasets will
then also be downloaded and cached here.

Example:
    >>> import pam.datasets
    >>> root = pam.datasets.zongo()     # folder given by PAM_ZONGO_DATA
    >>> config = ProcessingConfig.from_yaml(root / "sites" / "zongo" / "processing.yaml")
"""

# Standard library imports
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

# Third-party library imports
import yaml

METADATA_FILE = "dataset.yaml"


class DatasetNotFoundError(FileNotFoundError):
    """The folder of a dataset is not given, or is not that dataset."""


@dataclass(frozen=True)
class DatasetSpec:
    """
    A dataset expected by `pam`.

    Attributes:
        name (str): Name written in the `dataset.yaml` of the folder.
        version (str): Version the examples of this `pam` version were written for.
        env_var (str): Environment variable giving the folder.
        description (str): What the dataset holds, for error messages.
    """
    name: str
    version: str
    env_var: str
    description: str


ZONGO = DatasetSpec(
    name="pam-zongo-example",
    version="0.1.0",
    env_var="PAM_ZONGO_DATA",
    description="Zongo example dataset (two cameras, DEM and two example photographs)",
)


def zongo(path=None):
    """
    Folder of the Zongo example dataset.

    Args:
        path (str or Path, optional): Folder of the dataset. By default, the folder given by
            the `PAM_ZONGO_DATA` environment variable.

    Returns:
        Path: Root folder of the dataset (with `instruments/` and `sites/zongo/`).

    Raises:
        DatasetNotFoundError: If no folder is given, or if it is not this dataset.
    """
    return locate(ZONGO, path)


def locate(spec, path=None):
    """
    Finds and checks the folder of a dataset.

    Args:
        spec (DatasetSpec): The dataset.
        path (str or Path, optional): Folder of the dataset, before the environment variable.

    Returns:
        Path: The folder (absolute).

    Raises:
        DatasetNotFoundError: If no folder is given, if it does not exist, or if its
            `dataset.yaml` is missing or names another dataset.

    Warns:
        UserWarning: If the dataset version differs from the expected one: the files may not
            be those the examples were written for (e.g. an outdated copy).
    """
    folder = path if path is not None else os.environ.get(spec.env_var)
    if not folder:
        raise DatasetNotFoundError(
            f"The {spec.description} is not found: set the environment variable "
            f"{spec.env_var} to its folder, e.g. for a conda environment:\n"
            f"    conda env config vars set {spec.env_var}=/path/to/the/folder\n"
            "(then reactivate the environment). The dataset is not published yet: ask the "
            "authors of pam for a copy.")

    folder = Path(folder).expanduser().resolve()
    metadata_file = folder / METADATA_FILE
    if not folder.is_dir():
        raise DatasetNotFoundError(f"{folder} (from {spec.env_var} or path) is not a folder.")
    if not metadata_file.is_file():
        raise DatasetNotFoundError(f"{folder} is not a pam dataset: no {METADATA_FILE}.")

    with open(metadata_file) as stream:
        metadata = yaml.safe_load(stream) or {}
    if metadata.get("name") != spec.name:
        raise DatasetNotFoundError(f"{folder} holds the dataset {metadata.get('name')!r}, "
                                   f"not {spec.name!r}.")
    version = str(metadata.get("version"))
    if version != spec.version:
        warnings.warn(f"{folder} holds version {version} of {spec.name}; this version of pam "
                      f"expects {spec.version}. Results may differ from the documentation.",
                      stacklevel=3)
    return folder
