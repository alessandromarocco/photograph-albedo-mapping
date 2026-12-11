"""
Unit tests for the camera configuration files (instrument, calibration, installation) and the
check of the photographs against them. All files are synthetic.
"""

from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pytest
import yaml

# Local application imports
from pam import data
from pam.config.settings import (
    AtmosphereConfig, BandConfig, CameraConfig, InstrumentConfig, ProcessingConfig,
    RadiometricCalibration)
from pam.io.exif import ExposureSetting
from pam.pipeline.georeference import check_photo
from pam.radiometry.calibration import dn_to_radiance

SETTING = ExposureSetting(iso=200, exposure_time=Fraction(1, 640), aperture=8.0, focal_length=24.0)


@pytest.fixture
def files():
    """Contents of the three files of a two-band camera."""
    return {
        "instrument": {
            "model": "Test camera", "serial": "0123", "fwidth": 0.036, "fheight": 0.024,
            "rsr_file": "RSR.csv",
            "bands": {"long": {"raw_channel": "blue", "wavelength": 0.8},
                      "short": {"raw_channel": "red", "wavelength": 0.7}},
        },
        # As written by pam_spectralon: other metadata and fit statistics are ignored
        "calibration": {
            "metadata": {"session": "s", "camera_serial": "0123",
                         "exposure_setting": SETTING.text},
            "bands": {"long": {"gain": 0.5, "offset": 1.0, "min_val": 10.0, "max_val": 900.0,
                               "r2": 0.99},
                      "short": {"gain": 0.2, "offset": 0.0, "min_val": 20.0, "max_val": 800.0,
                                "r2": 0.98}},
        },
        "installation": {
            "camera_id": "nir", "instrument": "../instruments/0123/instrument.yaml",
            "calibration": "../instruments/0123/calibration.yaml",
            "utc_offset": 2.0, "focallength": 0.024,
            "pose": {"obscoords": [1.0, 2.0, 3.0], "tgtcoords": [4.0, 5.0, 6.0], "roll": 0.5},
            "glass_transmittance": {"long": 0.8, "short": 0.9},
        },
    }


def write(folder, files):
    """Writes the files as in a dataset and returns the installation path."""
    body, site = folder / "instruments" / "0123", folder / "site"
    for directory in (body, site):
        directory.mkdir(parents=True, exist_ok=True)
    for path, name in ((body / "instrument.yaml", "instrument"),
                       (body / "calibration.yaml", "calibration"),
                       (site / "camera.yaml", "installation")):
        path.write_text(yaml.safe_dump(files[name], sort_keys=False))
    return site / "camera.yaml"


# ==============================================================================
# ASSEMBLY
# ==============================================================================

def test_installation_assembles_the_three_files(files, tmp_path):
    config = CameraConfig.from_yaml(write(tmp_path, files))

    assert (config.camera_id, config.utc_offset, config.roll) == ("nir", 2.0, 0.5)
    assert (config.focallength, config.fwidth, config.fheight) == (0.024, 0.036, 0.024)
    np.testing.assert_array_equal(config.tgtcoords, [4.0, 5.0, 6.0])
    assert config.rsr_file == str(tmp_path / "instruments" / "0123" / "RSR.csv")
    assert config.bands["long"] == BandConfig(
        wavelength=0.8, raw_channel="blue", gain=0.5, offset=1.0, min_val=10.0, max_val=900.0,
        transmitivity=0.8)
    assert (config.serial, config.exposure_setting) == ("0123", "ISO 200, 1/640 s, f/8, 24 mm")


def test_single_glass_transmittance_applies_to_all_bands(files, tmp_path):
    files["installation"]["glass_transmittance"] = 1.0
    config = CameraConfig.from_yaml(write(tmp_path, files))
    assert [band.transmitivity for band in config.bands.values()] == [1.0, 1.0]


def test_georeferencing_only_installation(files, tmp_path):
    """Without calibration, the camera can be projected but gives no radiance."""
    del files["installation"]["calibration"], files["installation"]["glass_transmittance"]
    config = CameraConfig.from_yaml(write(tmp_path, files))

    assert config.exposure_setting is None
    with pytest.raises(ValueError, match="no radiometric calibration"):
        dn_to_radiance(np.array([100.0]), config.bands["long"])


def test_instrument_alone(files, tmp_path):
    """A body can be loaded without any site (Spectralon calibration)."""
    write(tmp_path, files)
    instrument = InstrumentConfig.from_yaml(tmp_path / "instruments" / "0123" / "instrument.yaml")
    assert instrument.serial == "0123"
    assert instrument.bands["short"].raw_channel == "red"


@pytest.mark.parametrize("change, message", [
    (lambda f: f["calibration"]["metadata"].update(camera_serial="9999"), "for body 9999"),
    (lambda f: f["calibration"]["bands"].pop("long"), "calibrated bands"),
    (lambda f: f["calibration"]["bands"]["long"].pop("gain"), "gain"),
    (lambda f: f["calibration"]["metadata"].pop("exposure_setting"), "exposure_setting"),
    (lambda f: f["installation"].pop("glass_transmittance"), "glass_transmittance is missing"),
    (lambda f: f["installation"].update(glass_transmittance=95.5), "glass_transmittance must"),
    (lambda f: f["installation"]["glass_transmittance"].pop("long"), "long"),
    (lambda f: f["installation"]["pose"].pop("roll"), "roll"),
    (lambda f: f["installation"].update(fwidth=0.03), "unknown keys"),
    (lambda f: f["instrument"]["bands"]["long"].update(gain=1.0), "unknown keys"),
])
def test_inconsistent_files_are_refused(files, tmp_path, change, message):
    change(files)
    with pytest.raises(ValueError, match=message):
        CameraConfig.from_yaml(write(tmp_path, files))


# ==============================================================================
# TEMPLATES
# ==============================================================================

@pytest.mark.parametrize("name, loader", [
    ("instrument.yaml", InstrumentConfig.from_yaml),
    ("calibration.yaml", RadiometricCalibration.from_yaml),
    ("installation.yaml", CameraConfig.from_yaml),
    ("atmosphere.yml", AtmosphereConfig.from_yaml),
    ("processing.yaml", ProcessingConfig.from_yaml),
])
def test_templates_are_refused_until_filled(name, loader):
    with pytest.raises(ValueError, match="template values to replace: .*"):
        loader(data.path("templates", name))


def test_filled_templates_are_valid(tmp_path):
    """The templates have the keys the loaders expect: filled in, they assemble."""
    def filled(name, **values):
        text = data.path("templates", name).read_text()
        content = yaml.safe_load(text)
        content.update(values)
        return content

    body = tmp_path / "instruments" / "0123"
    body.mkdir(parents=True)
    bands = {"vis_blue": {"raw_channel": "blue", "wavelength": 0.46},
             "vis_green": {"raw_channel": "green", "wavelength": 0.53},
             "vis_red": {"raw_channel": "red", "wavelength": 0.60}}
    (body / "instrument.yaml").write_text(yaml.safe_dump(filled(
        "instrument.yaml", model="m", serial="0123", fwidth=0.036, fheight=0.024,
        rsr_file="RSR.csv", bands=bands)))
    calibration = {name: {"gain": 0.05, "offset": 0.0, "min_val": 1.0, "max_val": 9000.0}
                   for name in bands}
    (body / "calibration.yaml").write_text(yaml.safe_dump(filled(
        "calibration.yaml", metadata={"camera_serial": "0123",
                                      "exposure_setting": SETTING.text}, bands=calibration)))
    installation = tmp_path / "installation.yaml"
    installation.write_text(yaml.safe_dump(filled(
        "installation.yaml", camera_id="vis", instrument="instruments/0123/instrument.yaml",
        calibration="instruments/0123/calibration.yaml", utc_offset=2.0, focallength=0.024,
        pose={"obscoords": [0, 0, 0], "tgtcoords": [0, 1, 0], "roll": 0.0},
        glass_transmittance=1.0)))

    config = CameraConfig.from_yaml(installation)

    assert config.bands["vis_red"].gain == 0.05
    assert config.exposure_setting == SETTING.text


# ==============================================================================
# PHOTOGRAPHS
# ==============================================================================

def photo_exif(serial="0123", setting=SETTING):
    """Replaces the EXIF of a photograph."""
    return patch.multiple("pam.pipeline.georeference",
                          read_camera_id=lambda path: {"serial": serial},
                          read_exposure_setting=lambda path: setting)


def test_exposure_setting_names():
    assert SETTING.text == "ISO 200, 1/640 s, f/8, 24 mm"
    assert SETTING.label == "ISO200_1-640s_f8_24mm"


def test_check_photo(files, tmp_path):
    config = CameraConfig.from_yaml(write(tmp_path, files))

    with photo_exif():
        check_photo("photo.cr2", config)
    with photo_exif(serial="9999"), pytest.raises(ValueError, match="body 9999"):
        check_photo("photo.cr2", config)
    other = ExposureSetting(100, Fraction(1, 640), 8.0, 24.0)
    with photo_exif(setting=other), pytest.raises(ValueError, match="ISO 100"):
        check_photo("photo.cr2", config)


def test_check_photo_without_expected_values():
    """Nothing expected, nothing read: the file does not even exist."""
    check_photo("missing.cr2", CameraConfig(camera_id="vis", obscoords=np.zeros(3)))
