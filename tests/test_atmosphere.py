"""
Unit tests for pam.radiometry.atmosphere and pam.geometry.solar.

The radiative transfer model is replaced by a fake model implementing the
IrradianceModel interface, so the tests run without SBDART (except one short real run).
"""

import os
from datetime import datetime, timezone

import pytest
import numpy as np
import pandas as pd

# Local application imports
from pam.config.settings import AtmosphereConfig
from pam.core.raster import DEM
from pam.geometry.solar import SunPosition, solar_position
from pam.radiometry import atmosphere
from pam.radiometry.atmosphere import (
    SBDARTModel, standard_pressure, compute_flat_irradiance, compute_illumination_cosine,
    apply_topographic_correction, compute_global_irradiance
)


# ==============================================================================
# FIXTURES & MOCKS
# ==============================================================================

WL = np.array([0.4, 0.5, 0.6])
TIME = datetime(2023, 10, 14, 16, 0, tzinfo=timezone.utc)


class FakeModel:
    """Irradiance model whose direct irradiance grows linearly with elevation."""

    def __init__(self):
        self.calls = []

    def spectrum(self, elevation, time_utc, lat, lon):
        self.calls.append((elevation, time_utc, lat, lon))
        e_dir = np.full(WL.size, elevation / 10.0)
        e_dif = np.full(WL.size, 100.0)
        return WL, e_dir, e_dif


@pytest.fixture
def dem():
    """A 3x4 DEM (10 m cells) on the Zongo glacier (UTM 19S), from 4900 to 5450 m."""
    data = np.array([[4900.0, 5000.0, 5100.0, 5200.0],
                     [5000.0, 5100.0, 5200.0, 5300.0],
                     [5150.0, 5250.0, 5350.0, 5450.0]])
    return DEM(data, cols=4, rows=3, xmin=591600.0, ymin=8199900.0, dl=10.0, crs="EPSG:32719")


# ==============================================================================
# TESTS: SOLAR POSITION
# ==============================================================================

def test_solar_position_requires_aware_time():
    """Naive times are rejected: all pipeline times are timezone-aware UTC."""
    with pytest.raises(ValueError):
        solar_position(datetime(2023, 10, 14, 16, 0), -16.27, -68.14)


def test_solar_position_zongo_near_noon():
    """At Zongo (16°S) in mid-October, the sun is high and to the north at local solar noon."""
    sun = solar_position(TIME, -16.27, -68.14)

    assert isinstance(sun, SunPosition)
    assert 0.0 < sun.zenith < 20.0
    assert sun.azimuth < 60.0 or sun.azimuth > 300.0


# ==============================================================================
# TESTS: FLAT IRRADIANCE
# ==============================================================================

def test_flat_irradiance_interpolated_over_dem(dem):
    """Spectra computed at a few elevations are interpolated at each DEM cell."""
    model = FakeModel()

    e_dir, e_dif, wavelengths = compute_flat_irradiance(dem, TIME, model)

    assert e_dir.shape == e_dif.shape == (3, 4, WL.size)
    np.testing.assert_array_equal(wavelengths, WL)
    # The fake direct irradiance is linear in elevation, so interpolation is exact
    np.testing.assert_allclose(e_dir[:, :, 0], dem.data / 10.0)
    np.testing.assert_allclose(e_dif, 100.0)


def test_flat_irradiance_runs_model_at_dem_center(dem):
    """The model runs a few times, at the DEM center location and acquisition time."""
    model = FakeModel()

    compute_flat_irradiance(dem, TIME, model)

    assert 3 <= len(model.calls) < dem.data.size
    _, time_utc, lat, lon = model.calls[0]
    assert time_utc == TIME
    assert -17.0 < lat < -16.0 and -69.0 < lon < -68.0


# ==============================================================================
# TESTS: SBDART ELEVATION AND PRESSURE
# ==============================================================================

@pytest.fixture
def sbdart_inputs(monkeypatch):
    """Records the AtmosRT arguments of each SBDART run, without running SBDART."""
    inputs = []

    class FakeSBdart:
        def __init__(self, *args, **kwargs):
            inputs.append(kwargs)
            self.target = kwargs.get('target', '.')

        def spectrum(self):
            assert os.path.isdir(self.target)
            return pd.DataFrame({'direct': [1.0] * 3, 'global': [1.5] * 3}, index=WL)

    monkeypatch.setattr(atmosphere.atmosrt, 'SBdart', FakeSBdart)
    return inputs


def atm_config(**kwargs):
    return AtmosphereConfig(pollution='pristine', temperature=5.0,
                            relative_humidity=45.0, angstroms_exponent=1.6,
                            atmosphere='tropical', lower_limit=0.28, upper_limit=2.8,
                            resolution=0.01, **kwargs)


def test_standard_pressure():
    assert standard_pressure(0.0) == pytest.approx(1013.25)
    assert standard_pressure(5100.0) == pytest.approx(533.0, abs=0.5)


def test_sbdart_elevation_enters_through_pressure_only(sbdart_inputs):
    """SBDART elevation (ZOUT) stays 0: pressure and elevation must not be counted twice."""
    model = SBDARTModel(atm_config())
    for elevation in (4900.0, 5100.0, 5500.0):
        model.spectrum(elevation, TIME, -16.27, -68.14)

    assert [kw['elevation'] for kw in sbdart_inputs] == [0, 0, 0]
    pressures = [kw['pressure'] for kw in sbdart_inputs]
    assert pressures[0] > pressures[1] > pressures[2]
    assert pressures[1] == pytest.approx(533.0, abs=0.5)


def test_sbdart_runs_in_a_temporary_folder(sbdart_inputs, tmp_path, monkeypatch):
    """AtmosRT works in `target`: never the current directory, removed after the run."""
    monkeypatch.chdir(tmp_path)
    SBDARTModel(atm_config()).spectrum(5100.0, TIME, -16.27, -68.14)

    target = sbdart_inputs[0]['target']
    assert target not in ('.', str(tmp_path))
    assert not os.path.exists(target)
    assert list(tmp_path.iterdir()) == []


def test_sbdart_runs_from_a_read_only_directory(tmp_path, monkeypatch):
    """Real SBDART run (~0.3 s) with a read-only current directory (e.g. a shared dataset)."""
    tmp_path.chmod(0o555)
    if os.access(tmp_path, os.W_OK):
        pytest.skip("permissions are not enforced (root)")
    monkeypatch.chdir(tmp_path)
    try:
        wavelengths, e_dir, e_dif = SBDARTModel(atm_config()).spectrum(
            5100.0, TIME, -16.27, -68.14)
    finally:
        tmp_path.chmod(0o755)

    assert wavelengths.size > 100
    assert np.all(np.isfinite(e_dir)) and e_dir.max() > 0
    assert np.all(e_dif >= 0)


def test_sbdart_given_pressure_used_as_is(sbdart_inputs):
    SBDARTModel(atm_config(pressure=667.0)).spectrum(3410.0, TIME, -16.5, -68.1)
    assert sbdart_inputs[0]['pressure'] == 667.0
    assert sbdart_inputs[0]['elevation'] == 0


# ==============================================================================
# TESTS: TOPOGRAPHIC CORRECTION
# ==============================================================================

def test_illumination_cosine_flat_terrain():
    """On flat terrain, cos(theta_sc) = cos(theta_s) whatever the aspect."""
    slope = np.zeros((2, 2))
    aspect = np.array([[0.0, 1.0], [2.0, 3.0]])

    cos_sc = compute_illumination_cosine(slope, aspect, solar_zenith=30.0, solar_azimuth=0.0)

    np.testing.assert_allclose(cos_sc, np.cos(np.radians(30.0)))


def test_illumination_cosine_sun_facing_and_shaded_slopes():
    """A slope facing the sun at normal incidence gets 1; a steep slope facing away gets 0."""
    slope = np.radians(np.array([[30.0, 80.0]]))
    aspect = np.radians(np.array([[0.0, 180.0]]))

    cos_sc = compute_illumination_cosine(slope, aspect, solar_zenith=30.0, solar_azimuth=0.0)

    np.testing.assert_allclose(cos_sc, [[1.0, 0.0]], atol=1e-12)


def test_topographic_correction_scales_each_component():
    """Direct is scaled by cos(theta_sc), diffuse by the sky-view factor, on every wavelength."""
    e_dir = np.full((1, 2, WL.size), 800.0)
    e_dif = np.full((1, 2, WL.size), 100.0)
    cos_sc = np.array([[1.0, 0.5]])
    sky_view = np.array([[1.0, 0.8]])

    e_dir_topo, e_dif_topo = apply_topographic_correction(e_dir, e_dif, cos_sc, sky_view)

    np.testing.assert_allclose(e_dir_topo[0, :, 0], [800.0, 400.0])
    np.testing.assert_allclose(e_dif_topo[0, :, 2], [100.0, 80.0])


def test_global_irradiance_is_direct_plus_diffuse(dem):
    """On flat open terrain, E_global = E_direct * cos(theta_s) + E_diffuse."""
    flat = np.zeros(dem.data.shape)
    sun = SunPosition(zenith=60.0, azimuth=0.0)

    e_global, wavelengths = compute_global_irradiance(
        dem, TIME, FakeModel(), slope=flat, aspect=flat, sky_view=np.ones(dem.data.shape), sun=sun
    )

    assert e_global.shape == (3, 4, WL.size)
    np.testing.assert_allclose(e_global[:, :, 1], dem.data / 10.0 * 0.5 + 100.0)
