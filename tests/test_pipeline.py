"""
Unit tests for the processing configuration and the albedo result files.

The full pipeline (RAW photographs, SBDART, emulator) is checked on real data against the
legacy chain, outside the test suite.
"""

from datetime import datetime, timezone

import pytest
import numpy as np
import rasterio

# Local application imports
from pam.config.settings import CameraConfig, ProcessingConfig
from pam.core.raster import Raster
from pam.geometry.solar import SunPosition
from pam.inversion.retrieval import InversionResult
from pam.io.results import load_products, products_to_bands, save_products
from pam.pipeline.albedo import AlbedoProducts


def write_config(folder, **overrides):
    """Writes a processing configuration with relative paths in `folder`."""
    lines = {
        "dem": "site/dem.tif",
        "atmosphere": "../repo/atm.yml",
        "anisotropy_coefficients": "/abs/ren.csv",
        "inversion": "inv.yaml",
        "emulator": "~/emu.npz",
        **overrides,
    }
    text = "\n".join(f"{key}: {value}" for key, value in lines.items())
    text += "\ncameras:\n  vis: cams/vis.yaml\n  nir: cams/nir.yaml\n"
    path = folder / "processing.yaml"
    path.write_text(text)
    return path


def test_processing_config_paths_relative_to_file(tmp_path):
    config = ProcessingConfig.from_yaml(write_config(tmp_path))

    assert config.dem == tmp_path / "site" / "dem.tif"
    assert config.atmosphere == (tmp_path / ".." / "repo" / "atm.yml").resolve()
    assert str(config.anisotropy_coefficients) == "/abs/ren.csv"
    assert not str(config.emulator).startswith("~")
    assert config.cameras["nir"] == tmp_path / "cams" / "nir.yaml"
    assert (config.irradiance_mode, config.surface) == ("pixel", "ice")


def test_processing_config_rejects_unknown_options(tmp_path):
    with pytest.raises(ValueError, match="irradiance_mode"):
        ProcessingConfig.from_yaml(write_config(tmp_path, irradiance_mode="mean"))


def test_camera_rsr_file_relative_to_config():
    """Repository camera configurations find their RSR files from any working directory."""
    config = CameraConfig.from_yaml("data/camsettings_vis.yaml")

    assert config.rsr_file.endswith("data/calibration/RSR_vis.csv")
    assert __import__("pathlib").Path(config.rsr_file).is_absolute()


@pytest.fixture
def products():
    shape = (3, 4)
    inversion = InversionResult(
        params={"rds": np.full(shape, 1500.0), "solzen": np.full(shape, 35.0)},
        rmse=np.full(shape, 0.002), lut_index=np.zeros(shape, int), bands=("vis_blue", "nir_red"),
    )
    bba = np.full(shape, 0.2)
    bba[0, 0] = np.nan
    return AlbedoProducts(
        time_utc=datetime(2023, 10, 14, 13, 59, 11, tzinfo=timezone.utc),
        sun=SunPosition(zenith=34.95, azimuth=60.0),
        wavelengths={"vis_red": 0.60, "vis_blue": 0.46},
        lambertian={"vis_red": np.full(shape, 0.5), "vis_blue": np.full(shape, 0.4)},
        spectral={"vis_red": np.full(shape, 0.45), "vis_blue": np.full(shape, 0.38)},
        inversion=inversion, bba=bba, lut_metadata={"solzen": 34.95},
    )


def test_products_band_order(products):
    """BBA, parameters (without the constant solzen), RMSE, then albedos by wavelength."""
    assert list(products_to_bands(products)) == [
        "bba", "rds", "inversion_rmse", "albedo_vis_blue", "albedo_vis_red",
        "lambertian_vis_blue", "lambertian_vis_red"]


def test_save_and_load_products(products, tmp_path):
    raster = Raster(None, cols=4, rows=3, xmin=591600.0, ymin=8199900.0, dl=10.0, crs="EPSG:32719")
    filename = tmp_path / "pam_20231014T135911Z.tif"

    save_products(products, raster, filename)
    bands, tags = load_products(filename)

    assert np.isnan(bands["bba"][0, 0])
    np.testing.assert_allclose(bands["bba"][1, 1], 0.2)
    np.testing.assert_allclose(bands["albedo_vis_blue"], 0.38)
    assert tags["TIME_UTC"] == "2023-10-14T13:59:11+00:00"
    assert float(tags["SUN_ZENITH"]) == pytest.approx(34.95)
    assert tags["INVERSION_BANDS"] == "vis_blue,nir_red"

    with rasterio.open(filename) as src:
        assert src.tags(4)["WAVELENGTH"] == "0.46"
        assert "WAVELENGTH" not in src.tags(1)
