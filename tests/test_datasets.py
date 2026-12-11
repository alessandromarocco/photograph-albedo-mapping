"""
Unit tests for pam.datasets: finding and checking the folder of an example dataset.
"""

import pytest

# Local application imports
from pam import datasets
from pam.datasets import ZONGO, DatasetNotFoundError


def make_dataset(folder, name=ZONGO.name, version=ZONGO.version):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dataset.yaml").write_text(f"name: {name}\nversion: {version}\n")
    return folder


def test_folder_from_environment_variable(tmp_path, monkeypatch):
    make_dataset(tmp_path / "zongo")
    monkeypatch.setenv(ZONGO.env_var, str(tmp_path / "zongo"))
    assert datasets.zongo() == tmp_path / "zongo"


def test_explicit_path_comes_first(tmp_path, monkeypatch):
    make_dataset(tmp_path / "given")
    monkeypatch.setenv(ZONGO.env_var, str(tmp_path / "other"))
    assert datasets.zongo(tmp_path / "given") == tmp_path / "given"


def test_missing_variable_explains_what_to_do(monkeypatch):
    monkeypatch.delenv(ZONGO.env_var, raising=False)
    with pytest.raises(DatasetNotFoundError, match=f"set the environment variable {ZONGO.env_var}"):
        datasets.zongo()


@pytest.mark.parametrize("content, message", [
    (None, "is not a folder"),
    ("", "no dataset.yaml"),
    ("name: another\nversion: 0.1.0\n", "holds the dataset 'another'"),
])
def test_wrong_folder_is_refused(tmp_path, content, message):
    folder = tmp_path / "data"
    if content is not None:
        folder.mkdir()
        if content:
            (folder / "dataset.yaml").write_text(content)
    with pytest.raises(DatasetNotFoundError, match=message):
        datasets.zongo(folder)


def test_other_version_warns(tmp_path):
    make_dataset(tmp_path, version="0.0.9")
    with pytest.warns(UserWarning, match="version 0.0.9 .* expects " + ZONGO.version):
        assert datasets.zongo(tmp_path) == tmp_path
