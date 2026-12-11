"""
Unit tests for pam.radiometry.calibration.

Covers the RSR loading, the channel integration of the spectral irradiance (whose
cubes are (rows, cols, wavelengths)), the DN to radiance conversion and the
Lambertian albedo.
"""

import pytest
import numpy as np
from scipy.interpolate import interp1d

# Local application imports
from pam.config.settings import BandConfig
from pam.radiometry.calibration import (
    load_rsr, convolve_irradiance, dn_to_radiance, lambertian_albedo
)


# ==============================================================================
# FIXTURES
# ==============================================================================

# SBDART-like wavelength grid (µm): 253 values
WL = np.arange(0.28, 2.8 + 1e-9, 0.01)

# Deliberately non-square grid, with no dimension equal to len(WL)
ROWS, COLS = 4, 7

VIS_BANDS = ["vis_red", "vis_green", "vis_blue"]


@pytest.fixture
def rsr(tmp_path):
    """Synthetic VIS RSR: Gaussian curves on 0.35-1.10 µm, with a comment line."""
    wl = np.round(np.arange(0.35, 1.10001, 0.01), 2)
    curves = {"blue": (0.46, 0.035), "green": (0.53, 0.04), "red": (0.60, 0.04)}
    table = np.column_stack([wl] + [np.exp(-0.5 * ((wl - c) / s)**2) for c, s in curves.values()])
    path = tmp_path / "RSR.csv"
    path.write_text("# Synthetic RSR\nwavelength," + ",".join(curves) + "\n"
                    + "\n".join(",".join(f"{v:.4f}" for v in row) for row in table))
    return load_rsr(path, VIS_BANDS)


@pytest.fixture
def band():
    """A channel calibration: L = 0.01 * DN - 100, valid for 20000 < DN < 60000."""
    return BandConfig(wavelength=0.46, min_val=20000, max_val=60000,
                      gain=0.01, offset=100.0, transmitivity=0.9)


# ==============================================================================
# TESTS: RSR
# ==============================================================================

def test_load_rsr_normalized_curves(rsr):
    """Each RSR is normalized by its area and vanishes outside the measured range."""
    assert set(rsr) == set(VIS_BANDS)

    wl = np.linspace(0.3, 1.0, 2001)
    for rsr_func in rsr.values():
        assert np.trapezoid(rsr_func(wl), wl) == pytest.approx(1.0, rel=1e-2)
        assert rsr_func(2.0) == 0.0


def test_load_rsr_full_band_name_column(tmp_path):
    """A CSV column named after the full band name is used as is."""
    csv = tmp_path / "rsr.csv"
    csv.write_text("wavelength,vis_blue\n0.4,1\n0.5,1\n")

    rsr = load_rsr(csv, ["vis_blue"])

    assert rsr["vis_blue"](0.45) == pytest.approx(10.0)  # 1 / area (0.1)


# ==============================================================================
# TESTS: CHANNEL INTEGRATION
# ==============================================================================

def test_constant_irradiance_is_preserved(rsr):
    """A spectrally flat irradiance E must give E_c = E for every channel."""
    e_global = np.full((ROWS, COLS, WL.size), 1.0)

    e_bands = convolve_irradiance(e_global, WL, rsr)

    assert set(e_bands) == set(VIS_BANDS)
    for tag, e_band in e_bands.items():
        assert e_band.shape == (ROWS, COLS), f"Wrong output shape for {tag}"
        np.testing.assert_allclose(e_band, 1.0, rtol=1e-12)


def test_spatial_pattern_is_preserved(rsr):
    """Integration must run along the wavelength axis only, keeping each pixel's value."""
    spatial_field = np.arange(ROWS * COLS, dtype=float).reshape(ROWS, COLS) + 1.0
    e_global = spatial_field[:, :, np.newaxis] * np.ones(WL.size)

    e_bands = convolve_irradiance(e_global, WL, rsr)

    for e_band in e_bands.values():
        np.testing.assert_allclose(e_band, spatial_field, rtol=1e-12)


def test_rsr_weighting_with_box_response():
    """With a box RSR centred on 0.55 µm and E(λ) = λ, E_c is the mean wavelength 0.55."""
    # Box edges between grid nodes so that floating-point grid values (e.g. 0.6000000001)
    # fall unambiguously inside or outside; the response stays symmetric around 0.55
    rsr = {"box": interp1d([0.495, 0.605], [1.0, 1.0], bounds_error=False, fill_value=0.0)}
    e_global = np.ones((ROWS, COLS, 1)) * WL

    e_bands = convolve_irradiance(e_global, WL, rsr)

    np.testing.assert_allclose(e_bands["box"], 0.55, rtol=1e-3)


def test_square_grid_matching_wavelength_count(rsr):
    """A grid with len(WL) rows must not be integrated along the spatial axis."""
    spatial_field = np.linspace(1.0, 2.0, WL.size)[:, np.newaxis] * np.ones(COLS)
    e_global = spatial_field[:, :, np.newaxis] * np.ones(WL.size)

    e_bands = convolve_irradiance(e_global, WL, rsr)

    for e_band in e_bands.values():
        np.testing.assert_allclose(e_band, spatial_field, rtol=1e-12)


# ==============================================================================
# TESTS: RADIANCE & LAMBERTIAN ALBEDO
# ==============================================================================

def test_dn_to_radiance_linear_with_transmittance(band):
    """L = (gain * DN - offset) / transmittance inside the valid DN range."""
    radiance = dn_to_radiance(np.array([30000, 50000]), band)

    np.testing.assert_allclose(radiance, [(300 - 100) / 0.9, (500 - 100) / 0.9])


def test_dn_to_radiance_recovers_surface_radiance_behind_glass(band):
    """A surface seen through the glass gives the same radiance as without glass."""
    surface = 300.0
    dn_behind_glass = (surface * band.transmitivity + band.offset) / band.gain

    radiance = dn_to_radiance(np.array([dn_behind_glass]), band)

    np.testing.assert_allclose(radiance, [surface])


def test_dn_to_radiance_masks_invalid_range(band):
    """DN at or beyond the calibration bounds are set to NaN; the input is not modified."""
    dn = np.array([[20000, 30000], [60000, 65535]], dtype=np.uint16)

    radiance = dn_to_radiance(dn, band)

    assert np.isnan(radiance[0, 0]) and np.isnan(radiance[1, 0]) and np.isnan(radiance[1, 1])
    assert not np.isnan(radiance[0, 1])
    assert dn[0, 0] == 20000


def test_lambertian_albedo():
    """alpha = pi * L / E; a Lambertian reflector of albedo 0.5 under E = 1000 has L = 500/pi."""
    albedo = lambertian_albedo(np.array([500.0 / np.pi]), np.array([1000.0]))

    np.testing.assert_allclose(albedo, 0.5)
