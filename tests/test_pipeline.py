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
from pam import data
from pam.config.settings import ProcessingConfig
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
        "anisotropy_coefficients": "ren.csv",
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
    # Absolute on every system: on Windows, "/abs/ren.csv" has no drive and is not absolute
    absolute = tmp_path / "elsewhere" / "ren.csv"
    folder = tmp_path / "config"
    folder.mkdir()
    config = ProcessingConfig.from_yaml(write_config(folder, anisotropy_coefficients=absolute))

    assert config.dem == folder / "site" / "dem.tif"
    assert config.atmosphere == tmp_path / "repo" / "atm.yml"
    assert config.anisotropy_coefficients == absolute
    assert not str(config.emulator).startswith("~")
    assert config.cameras["nir"] == folder / "cams" / "nir.yaml"
    assert (config.irradiance_mode, config.surface) == ("pixel", "ice")


def test_processing_config_rejects_unknown_options(tmp_path):
    with pytest.raises(ValueError, match="irradiance_mode"):
        ProcessingConfig.from_yaml(write_config(tmp_path, irradiance_mode="mean"))


@pytest.mark.parametrize("surface, emulator", [("ice", "glacier_ice_generic.npz"),
                                               ("snow", "snow_generic.npz")])
def test_processing_config_generic_defaults(tmp_path, surface, emulator):
    """Without them, the anisotropy, LUT grid and emulator are the generic data of pam."""
    path = tmp_path / "processing.yaml"
    path.write_text(f"dem: dem.tif\natmosphere: atm.yml\ncameras: {{vis: vis.yaml}}\n"
                    f"surface: {surface}\n")

    config = ProcessingConfig.from_yaml(path)

    assert config.anisotropy_coefficients == data.path("anisotropy", "ren2021_coefficients.csv")
    assert config.inversion == data.path("inversion", f"{surface}_lut.yaml")
    assert config.emulator == data.path("inversion", "emulators", emulator)
    assert all(p.exists() for p in (config.anisotropy_coefficients, config.inversion,
                                    config.emulator))
    assert config.inversion_bands is None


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
