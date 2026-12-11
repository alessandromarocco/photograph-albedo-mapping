"""
Unit tests for pam.radiometry.anisotropy (Ren et al. 2021 parameterization).
"""

import warnings

import pytest
import numpy as np

# Local application imports
from pam.geometry.angles import local_zenith_cosine
from pam.geometry.solar import SunPosition
from pam import data
from pam.radiometry.anisotropy import (
    Surface, ObservationGeometry, make_observation_geometry, topographic_zenith_angles,
    LambertianModel, Ren2021Model, load_ren2021_coefficients, select_coefficients,
    ren_p1_snow, ren_p2_ice,
)


# ==============================================================================
# FIXTURES
# ==============================================================================

@pytest.fixture(scope="module")
def coefficients():
    """Ren et al. (2021) Table 4 from the repository."""
    return load_ren2021_coefficients(data.path("anisotropy", "ren2021_coefficients.csv"))


def flat_geometry(view_zenith, view_azimuth, sun_zenith, sun_azimuth=0.0, shape=(1,)):
    """Geometry on flat terrain, angles in radians."""
    zeros = np.zeros(shape)
    return ObservationGeometry(view_zenith, view_azimuth, sun_zenith, sun_azimuth,
                               slope=zeros, aspect=zeros)


# ==============================================================================
# TESTS: GEOMETRY
# ==============================================================================

def test_local_zenith_cosine_flat_and_facing_slope():
    """Flat terrain keeps the zenith; a slope facing the direction removes its tilt."""
    zenith, azimuth = np.radians(40.0), np.radians(120.0)

    assert local_zenith_cosine(0.0, 1.0, zenith, azimuth) == pytest.approx(np.cos(zenith))
    assert local_zenith_cosine(zenith, azimuth, zenith, azimuth) == pytest.approx(1.0)


def test_topographic_zenith_angles_on_flat_terrain():
    """On flat terrain, the corrected zenith angles equal the original ones."""
    geometry = flat_geometry(np.radians(70.0), 0.0, np.radians(30.0))

    theta_vc, theta_sc = topographic_zenith_angles(geometry)

    np.testing.assert_allclose(theta_vc, np.radians(70.0))
    np.testing.assert_allclose(theta_sc, np.radians(30.0))


def test_make_observation_geometry_converts_degrees():
    """Viewing and solar angles in degrees are converted; terrain angles stay in radians."""
    slope = np.array([[0.1]])
    geometry = make_observation_geometry(np.array([[90.0]]), np.array([[180.0]]),
                                         SunPosition(zenith=30.0, azimuth=0.0), slope, slope)

    assert geometry.view_zenith[0, 0] == pytest.approx(np.pi / 2)
    assert geometry.view_azimuth[0, 0] == pytest.approx(np.pi)
    assert geometry.sun_zenith == pytest.approx(np.pi / 6)
    assert geometry.slope is slope


# ==============================================================================
# TESTS: COEFFICIENTS
# ==============================================================================

def test_coefficient_table_matches_ren2021(coefficients):
    """10 snow and 7 ice bands; the ice 560 nm band comes from Greuell and De Ruyter De Wildt."""
    assert (coefficients['surface'] == 'snow').sum() == 10
    assert (coefficients['surface'] == 'ice').sum() == 7

    ice_560 = coefficients[(coefficients['surface'] == 'ice')
                           & (coefficients['central_wavelength_nm'] == 560)].iloc[0]
    assert (ice_560['c1'], ice_560['c2'], ice_560['c3'], ice_560['theta_c']) == \
        (-0.0292, -0.0081, 0.00462, 0.5236)
    assert "Greuell" in ice_560['source']


def test_select_coefficients_inside_band(coefficients):
    """The VIS green and red channels (530, 600 nm) fall in the ice 520-600 nm band."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for wavelength_nm in (530.0, 600.0):
            assert select_coefficients(coefficients, 'ice', wavelength_nm)['c1'] == -0.0292


def test_select_coefficients_closest_band_warns(coefficients):
    """The NIR 720 nm channel uses the closest ice band (665-684 nm) with a warning."""
    with pytest.warns(UserWarning, match="36 nm"):
        coeffs = select_coefficients(coefficients, 'ice', 720.0)

    assert coeffs['theta_c'] == 0.176


def test_select_coefficients_unknown_surface(coefficients):
    with pytest.raises(ValueError):
        select_coefficients(coefficients, 'debris', 600.0)


# ==============================================================================
# TESTS: PARAMETERIZATION SCHEMES
# ==============================================================================

COEFFS = dict(c1=-0.0292, c2=-0.0081, c3=0.00462, theta_c=0.5236)


def test_p2_ice_nadir_analytic():
    """At nadir (theta_vc = 0), only g1 = 1 remains: f̃ = [c1/3 + c3 (1/4 - π²/16)] exp(θsc/θc)."""
    theta_sc = np.radians(30.0)
    expected = (COEFFS['c1'] / 3 + COEFFS['c3'] * (0.25 - np.pi**2 / 16)) \
        * np.exp(theta_sc / COEFFS['theta_c'])

    assert ren_p2_ice(0.0, theta_sc, 1.234, **COEFFS) == pytest.approx(expected)


def test_p1_snow_nadir_analytic():
    """At nadir (theta_vc = 0): f̃ = [c1 (1/2 - π²/8) + c3 (1/4 - π²/16)] exp(θsc/θc)."""
    theta_sc = np.radians(30.0)
    expected = (COEFFS['c1'] * (0.5 - np.pi**2 / 8) + COEFFS['c3'] * (0.25 - np.pi**2 / 16)) \
        * np.exp(theta_sc / COEFFS['theta_c'])

    assert ren_p1_snow(0.0, theta_sc, 1.234, **COEFFS) == pytest.approx(expected)


def test_p2_ice_forward_scattering():
    """Ice reflects more towards the forward direction (phi = 180°) than backwards (phi = 0)."""
    theta_vc, theta_sc = np.radians(60.0), np.radians(30.0)

    forward = ren_p2_ice(theta_vc, theta_sc, np.pi, **COEFFS)
    backward = ren_p2_ice(theta_vc, theta_sc, 0.0, **COEFFS)

    assert forward > backward


def test_correction_symmetric_in_relative_azimuth():
    """Only cos(phi) and cos²(phi) appear: swapping camera and sun azimuths changes nothing."""
    theta_vc, theta_sc = np.radians(60.0), np.radians(30.0)

    assert ren_p2_ice(theta_vc, theta_sc, np.radians(70.0), **COEFFS) == \
        pytest.approx(ren_p2_ice(theta_vc, theta_sc, np.radians(-70.0), **COEFFS))


# ==============================================================================
# TESTS: MODELS
# ==============================================================================

def test_lambertian_model_is_identity():
    albedo = np.array([[0.2, np.nan]])
    corrected = LambertianModel().correct(albedo, 0.6, None, np.ones((1, 2)))

    np.testing.assert_array_equal(corrected, albedo)
    assert corrected is not albedo


@pytest.mark.filterwarnings("ignore:Wavelength 600 nm is outside the calibrated bands for 'snow'")
def test_ren_model_corrects_by_surface_class(coefficients):
    """Ice and snow pixels get their own scheme; other pixels keep the Lambertian albedo."""
    shape = (1, 3)
    geometry = flat_geometry(np.full(shape, np.radians(70.0)), np.full(shape, np.pi),
                             np.radians(40.0), 0.0, shape=shape)
    surface = np.array([[Surface.ICE, Surface.SNOW, Surface.OTHER]])
    albedo_lamb = np.full(shape, 0.5)
    model = Ren2021Model(coefficients)

    f_tilde = model.correction_term(0.6, geometry, surface)
    albedo = model.correct(albedo_lamb, 0.6, geometry, surface)

    ice = ren_p2_ice(np.radians(70.0), np.radians(40.0), np.pi,
                     **select_coefficients(coefficients, 'ice', 600.0))
    snow = ren_p1_snow(np.radians(70.0), np.radians(40.0), np.pi,
                       **select_coefficients(coefficients, 'snow', 600.0))
    np.testing.assert_allclose(f_tilde[0, :2], [ice, snow])
    assert np.isnan(f_tilde[0, 2])
    np.testing.assert_allclose(albedo[0], [0.5 - ice, 0.5 - snow, 0.5])


def test_ren_model_does_not_clip(coefficients):
    """Out-of-range albedos are kept as is, so that later filters can discard them."""
    geometry = flat_geometry(np.radians(10.0), 0.0, np.radians(20.0))
    surface = np.array([Surface.ICE])

    albedo = Ren2021Model(coefficients).correct(np.array([1.3]), 0.6, geometry, surface)

    assert albedo[0] > 1.0
