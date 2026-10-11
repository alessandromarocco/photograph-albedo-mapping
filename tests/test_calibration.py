"""
Unit tests for the irradiance chain of pam.radiometry.

This test suite checks the channel integration of the spectral irradiance
(RadiometricConverter.compute_convolved_irradiance) against the array layout
produced by AtmosphericEngine: irradiance cubes are (rows, cols, wavelengths)
and the global irradiance is the sum of the direct and diffuse components.
"""

import pytest
import numpy as np
from scipy.interpolate import interp1d

# Local application imports
from pam.radiometry.calibration import RadiometricConverter
from pam.radiometry.atmosphere import AtmosphericEngine


# ==============================================================================
# FIXTURES & MOCKS
# ==============================================================================

# SBDART-like wavelength grid (µm): 253 values
WL = np.arange(0.28, 2.8 + 1e-9, 0.01)

# Deliberately non-square grid, with no dimension equal to len(WL)
ROWS, COLS = 4, 7


class MockBandConfig:
    """A lightweight mock of the BandConfig dataclass."""
    def __init__(self, wavelength):
        self.wavelength = wavelength


class MockCameraConfig:
    """A lightweight mock of the CameraConfig dataclass, using the real VIS RSR file."""
    def __init__(self):
        self.rsr_file = "data/calibration/RSR_vis.csv"
        self.bands = {
            "vis_red": MockBandConfig(0.60),
            "vis_green": MockBandConfig(0.53),
            "vis_blue": MockBandConfig(0.46),
        }


@pytest.fixture
def converter():
    """Provides a RadiometricConverter loaded with the real VIS RSR curves."""
    conv = RadiometricConverter()
    conv.add_camera_calibration(MockCameraConfig())
    return conv


# ==============================================================================
# TESTS: CHANNEL INTEGRATION
# ==============================================================================

def test_constant_irradiance_is_preserved(converter):
    """A spectrally flat irradiance E must give E_c = E for every channel."""
    e_global = np.full((ROWS, COLS, WL.size), 1.0)

    e_bands = converter.compute_convolved_irradiance(e_global, WL)

    assert set(e_bands.keys()) == {"vis_red", "vis_green", "vis_blue"}
    for tag, e_band in e_bands.items():
        assert e_band.shape == (ROWS, COLS), f"Wrong output shape for {tag}"
        np.testing.assert_allclose(e_band, 1.0, rtol=1e-12)


def test_spatial_pattern_is_preserved(converter):
    """Integration must run along the wavelength axis only, keeping each pixel's value."""
    spatial_field = np.arange(ROWS * COLS, dtype=float).reshape(ROWS, COLS) + 1.0
    e_global = spatial_field[:, :, np.newaxis] * np.ones(WL.size)

    e_bands = converter.compute_convolved_irradiance(e_global, WL)

    for e_band in e_bands.values():
        np.testing.assert_allclose(e_band, spatial_field, rtol=1e-12)


def test_rsr_weighting_with_box_response():
    """With a box RSR centred on 0.55 µm and E(λ) = λ, E_c is the mean wavelength 0.55."""
    conv = RadiometricConverter()
    # Box edges between grid nodes so that floating-point grid values (e.g. 0.6000000001)
    # fall unambiguously inside or outside; the response stays symmetric around 0.55
    conv.rsr_interp_funcs["box"] = interp1d(
        [0.495, 0.605], [1.0, 1.0], bounds_error=False, fill_value=0.0
    )
    e_global = np.ones((ROWS, COLS, 1)) * WL

    e_bands = conv.compute_convolved_irradiance(e_global, WL)

    np.testing.assert_allclose(e_bands["box"], 0.55, rtol=1e-3)


def test_square_grid_matching_wavelength_count(converter):
    """A grid with len(WL) rows must not be integrated along the spatial axis."""
    spatial_field = np.linspace(1.0, 2.0, WL.size)[:, np.newaxis] * np.ones(COLS)
    e_global = spatial_field[:, :, np.newaxis] * np.ones(WL.size)

    e_bands = converter.compute_convolved_irradiance(e_global, WL)

    for e_band in e_bands.values():
        np.testing.assert_allclose(e_band, spatial_field, rtol=1e-12)


# ==============================================================================
# TESTS: GLOBAL IRRADIANCE
# ==============================================================================

def test_global_irradiance_sums_direct_and_diffuse(monkeypatch):
    """get_global_irradiance must return E_direct + E_diffuse with the same wavelengths."""
    e_dir = np.full((ROWS, COLS, WL.size), 3.0)
    e_dif = np.full((ROWS, COLS, WL.size), 0.5)

    engine = AtmosphericEngine(config=None)
    monkeypatch.setattr(
        engine, "get_incident_irradiance", lambda dem, dtime: (e_dir, e_dif, WL)
    )

    e_global, wl = engine.get_global_irradiance(dem=None, dtime=None)

    assert e_global.shape == (ROWS, COLS, WL.size)
    np.testing.assert_allclose(e_global, 3.5)
    np.testing.assert_array_equal(wl, WL)
