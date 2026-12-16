"""
Unit tests for pam.inversion (forward model wrapper, band integration, LUT).

The BioSNICAR emulator is replaced by a fake emulator with an analytic spectrum, so the
tests run without the biosnicar package (except the check of the emulator file reader
against it).
"""

import json

import pytest
import numpy as np
from scipy.interpolate import interp1d

# Local application imports
from pam import data
from pam.config.settings import InversionConfig
from pam.inversion.bands import band_albedo, effective_wavelengths, resample_irradiance
from pam.inversion.forward import BIOSNICAR_WAVELENGTHS, BioSNICAREmulator, EmulatorNetwork
from pam.inversion.lut import (
    SpectralLUT, build_lut, load_legacy_lut, load_lut, parameter_grid, save_lut, select_rows
)
from pam.inversion.retrieval import LUTInversion, build_image_lut, valid_spectra


# ==============================================================================
# FIXTURES & MOCKS
# ==============================================================================

class FakeEmulator:
    """Mimics biosnicar.emulator.Emulator: albedo = a - b * wavelength, clamped like BioSNICAR."""
    param_names = ['a', 'b', 'direct', 'solzen']
    bounds = {'a': (0.0, 1.0), 'b': (0.0, 1.0), 'direct': (0.0, 1.0), 'solzen': (20.0, 80.0)}

    def predict_batch(self, points):
        lo = np.array([low for low, _ in self.bounds.values()])
        hi = np.array([high for _, high in self.bounds.values()])
        a, b, _, _ = np.clip(points, lo, hi).T
        return a[:, None] - b[:, None] * BIOSNICAR_WAVELENGTHS[None, :]


def box_rsr(low, high):
    """Box-shaped RSR between two wavelengths (µm), edges between grid nodes."""
    return interp1d([low, high], [1.0, 1.0], bounds_error=False, fill_value=0.0)


@pytest.fixture
def model():
    return BioSNICAREmulator(FakeEmulator(), fixed_params={'direct': 1})


# ==============================================================================
# TESTS: FORWARD MODEL
# ==============================================================================

def test_biosnicar_grid():
    """BioSNICAR uses 480 bands of 10 nm centred from 0.205 µm."""
    assert BIOSNICAR_WAVELENGTHS.size == 480
    assert BIOSNICAR_WAVELENGTHS[0] == pytest.approx(0.205)
    assert BIOSNICAR_WAVELENGTHS[-1] == pytest.approx(4.995)


def test_emulator_free_parameters_and_fixed_values(model):
    """Fixed parameters are hidden; scalars broadcast against arrays."""
    assert model.parameter_names == ['a', 'b', 'solzen']

    spectra = model.spectra({'a': np.array([0.5, 0.8]), 'b': 0.1, 'solzen': 30.0})

    assert spectra.shape == (2, 480)
    np.testing.assert_allclose(spectra[1], 0.8 - 0.1 * BIOSNICAR_WAVELENGTHS)


def test_emulator_rejects_unknown_and_missing_parameters():
    with pytest.raises(ValueError, match="Unknown"):
        BioSNICAREmulator(FakeEmulator(), fixed_params={'algae': 0})
    with pytest.raises(ValueError, match="Missing"):
        BioSNICAREmulator(FakeEmulator()).spectra({'a': 0.5})


class BuiltInDirectEmulator(FakeEmulator):
    """Emulator trained for direct light only: 'direct' is no input but a built-in value."""
    param_names = ['a', 'b', 'solzen']
    bounds = {'a': (0.0, 1.0), 'b': (0.0, 1.0), 'solzen': (0.0, 85.0)}
    _metadata = {'fixed_overrides': {'direct': 1, 'snow_algae': 0, 'layer_type': 1}}

    def predict_batch(self, points):
        a, b, _ = points.T
        return a[:, None] - b[:, None] * BIOSNICAR_WAVELENGTHS[None, :]


def test_emulator_accepts_parameters_built_in_with_the_same_value():
    """The same configuration works whether 'direct' is an input or built into the emulator."""
    model = BioSNICAREmulator(BuiltInDirectEmulator(), fixed_params={'direct': 1, 'snow_algae': 0})

    assert model.parameter_names == ['a', 'b', 'solzen']
    assert model.built_in_params['direct'] == 1
    spectra = model.spectra({'a': 0.5, 'b': 0.1, 'solzen': 10.0})
    np.testing.assert_allclose(spectra[0], 0.5 - 0.1 * BIOSNICAR_WAVELENGTHS)


def test_emulator_refuses_a_built_in_parameter_with_another_value():
    """An emulator trained for direct light cannot give diffuse-light spectra."""
    with pytest.raises(ValueError, match="direct=0 vs 1"):
        BioSNICAREmulator(BuiltInDirectEmulator(), fixed_params={'direct': 0})
    with pytest.raises(ValueError, match="Unknown"):
        BioSNICAREmulator(BuiltInDirectEmulator(), fixed_params={'glacier_algae': 0})


def test_emulator_warns_outside_training_bounds(model):
    """The emulator clamps silently; the wrapper must warn (e.g. Zongo SZA below 20°)."""
    with pytest.warns(UserWarning, match="'solzen' outside the emulator training bounds"):
        model.spectra({'a': 0.5, 'b': 0.1, 'solzen': np.array([10.0, 30.0])})


def write_emulator_file(path, **overrides):
    """Tiny emulator file in the BioSNICAR format: 2 inputs, 1 hidden layer of 3, 2 PCA."""
    rng = np.random.default_rng(0)
    arrays = {
        'weights_0': rng.normal(size=(2, 3)), 'biases_0': rng.normal(size=3),
        'weights_1': rng.normal(size=(3, 2)), 'biases_1': rng.normal(size=2),
        'pca_components': rng.normal(scale=0.1, size=(2, 480)),
        'pca_mean': np.full(480, 0.5),
        'input_min': np.array([100.0, 20.0]), 'input_max': np.array([1000.0, 80.0]),
        'flx_slr': np.ones(480),
        'metadata': np.array(json.dumps({
            'param_names': ['rds', 'solzen'],
            'bounds': {'rds': [100.0, 1000.0], 'solzen': [20.0, 80.0]},
            'fixed_overrides': {'direct': 1}})),
    }
    arrays.update(overrides)
    np.savez(path, **arrays)
    return arrays


def test_emulator_file_is_read_without_biosnicar(tmp_path):
    """Scaling, clip, ReLU network, PCA reconstruction, clip, as BioSNICAR predicts."""
    arrays = write_emulator_file(tmp_path / 'emu.npz')
    network = EmulatorNetwork.from_npz(tmp_path / 'emu.npz')

    points = np.array([[550.0, 50.0], [50.0, 90.0]])   # second row outside the bounds
    x = np.clip((points - [100.0, 20.0]) / np.array([900.0, 60.0]), 0, 1)
    hidden = np.maximum(x @ arrays['weights_0'] + arrays['biases_0'], 0)
    coefficients = hidden @ arrays['weights_1'] + arrays['biases_1']
    expected = np.clip(coefficients @ arrays['pca_components'] + 0.5, 0, 1)

    np.testing.assert_allclose(network.predict_batch(points), expected, rtol=1e-12)
    assert network.param_names == ['rds', 'solzen']
    assert network.bounds == {'rds': (100.0, 1000.0), 'solzen': (20.0, 80.0)}

    model = BioSNICAREmulator.from_file(tmp_path / 'emu.npz', fixed_params={'direct': 1})
    assert model.built_in_params == {'direct': 1}
    assert model.parameter_names == ['rds', 'solzen']
    with pytest.raises(ValueError, match="direct=0 vs 1"):
        BioSNICAREmulator.from_file(tmp_path / 'emu.npz', fixed_params={'direct': 0})


def test_emulator_file_with_missing_arrays_is_refused(tmp_path):
    arrays = write_emulator_file(tmp_path / 'emu.npz')
    del arrays['pca_mean']
    np.savez(tmp_path / 'broken.npz', **arrays)
    with pytest.raises(ValueError, match="pca_mean"):
        EmulatorNetwork.from_npz(tmp_path / 'broken.npz')


@pytest.mark.parametrize('emulator', ['glacier_ice_generic.npz', 'snow_generic.npz'])
def test_emulator_file_reader_matches_biosnicar(emulator):
    """Guards the copy of BioSNICAR's reader: run where biosnicar is installed (pam env).

    A failure means BioSNICAR changed its emulator file or its prediction: update
    `EmulatorNetwork` (and rebuild or check the emulators).
    """
    biosnicar_emulator = pytest.importorskip('biosnicar.emulator')
    path = data.path('inversion', 'emulators', emulator)
    reference = biosnicar_emulator.Emulator.load(str(path))
    network = EmulatorNetwork.from_npz(path)

    assert network.param_names == reference.param_names
    assert network.bounds == reference.bounds
    np.testing.assert_array_equal(network.flx_slr, reference.flx_slr)
    low = np.array([low for low, _ in reference.bounds.values()])
    high = np.array([high for _, high in reference.bounds.values()])
    points = np.random.default_rng(1).uniform(low - 0.1 * (high - low), high + 0.1 * (high - low),
                                              size=(2000, low.size))
    np.testing.assert_array_equal(network.predict_batch(points), reference.predict_batch(points))


# ==============================================================================
# TESTS: BAND INTEGRATION
# ==============================================================================

def test_band_albedo_of_flat_spectrum():
    """A spectrally flat albedo is unchanged by the integration, whatever the RSR."""
    spectra = np.full((3, 480), 0.4)
    rsr = {'vis': box_rsr(0.40, 0.50), 'nir': box_rsr(0.69, 0.91)}

    albedo = band_albedo(spectra, BIOSNICAR_WAVELENGTHS, rsr)

    for values in albedo.values():
        np.testing.assert_allclose(values, 0.4)


def test_band_albedo_is_rsr_average_not_point_value(model):
    """For a linear spectrum and a box RSR, the band albedo is the value at the box centre."""
    spectra = model.spectra({'a': 0.9, 'b': 0.5, 'solzen': 30.0})
    rsr = {'nir': box_rsr(0.69, 0.91)}  # nodes 0.695 ... 0.905, centre 0.80

    albedo = band_albedo(spectra, BIOSNICAR_WAVELENGTHS, rsr)

    assert albedo['nir'][0] == pytest.approx(0.9 - 0.5 * 0.80)


def test_band_albedo_weighted_by_irradiance():
    """Irradiance weighting: with all the light at the band start, the albedo there wins."""
    wl = BIOSNICAR_WAVELENGTHS
    spectrum = 0.9 - 0.5 * wl
    rsr = {'nir': box_rsr(0.69, 0.91)}
    irradiance = np.where(np.isclose(wl, 0.705), 1.0, 0.0)

    albedo = band_albedo(spectrum, wl, rsr, irradiance)

    assert albedo['nir'] == pytest.approx(0.9 - 0.5 * 0.705)


def test_band_albedo_rejects_band_outside_grid():
    with pytest.raises(ValueError, match="no response"):
        band_albedo(np.ones(480), BIOSNICAR_WAVELENGTHS, {'far': box_rsr(6.0, 7.0)})


def test_resample_irradiance_zero_outside_range():
    """SBDART covers 0.28-2.8 µm; the BioSNICAR grid extends to 0.2-5 µm."""
    irradiance = resample_irradiance([0.28, 2.8], [1000.0, 10.0], BIOSNICAR_WAVELENGTHS)

    assert irradiance[0] == 0.0 and irradiance[-1] == 0.0
    assert irradiance[np.argmin(np.abs(BIOSNICAR_WAVELENGTHS - 0.505))] > 0


# ==============================================================================
# TESTS: LOOK-UP TABLE
# ==============================================================================

def test_parameter_grid_order_and_size():
    """All combinations, last parameter fastest (same order as the former LUT)."""
    grid = parameter_grid({'a': (0.0, 1.0, 3), 'b': (0.0, 0.2, 2), 'solzen': (30, 30, 1)})

    assert len(grid['a']) == 6
    np.testing.assert_allclose(grid['a'], [0, 0, 0.5, 0.5, 1, 1])
    np.testing.assert_allclose(grid['b'], [0, 0.2] * 3)
    np.testing.assert_allclose(grid['solzen'], 30.0)


def test_build_lut_in_chunks(model):
    """Chunked construction gives the integrated albedo of every row."""
    grid = parameter_grid({'a': (0.5, 0.9, 5), 'b': (0.0, 0.4, 3), 'solzen': (30, 30, 1)})
    rsr = {'nir': box_rsr(0.69, 0.91)}

    lut = build_lut(model, grid, rsr, chunk_size=4)

    assert lut.size == 15
    np.testing.assert_allclose(lut.band_albedo['nir'], grid['a'] - grid['b'] * 0.80)
    assert lut.metadata['forward_model'] == 'BioSNICAREmulator'
    assert lut.metadata['fixed_params'] == {'direct': 1}
    assert lut.metadata['band_integration'] == 'rsr_flat'


def test_save_and_load_lut_roundtrip(model, tmp_path):
    grid = parameter_grid({'a': (0.5, 0.9, 3), 'b': (0.0, 0.4, 2), 'solzen': (30, 30, 1)})
    lut = build_lut(model, grid, {'vis': box_rsr(0.40, 0.50)}, metadata={'site': 'test'})
    filename = tmp_path / "lut.npz"

    save_lut(lut, filename)
    loaded = load_lut(filename)

    assert loaded.metadata == lut.metadata
    for name in lut.params:
        np.testing.assert_array_equal(loaded.params[name], lut.params[name])
    np.testing.assert_array_equal(loaded.band_albedo['vis'], lut.band_albedo['vis'])


def test_load_legacy_lut(tmp_path):
    """Former CSV columns are renamed to emulator parameters and band names."""
    csv = tmp_path / "master_platform_lut.csv"
    csv.write_text("RDS,Rho,BC,Dust,SZA,BBA,w1_046,w2_053,w3_060,w4_072,w5_076,w6_081\n"
                   "500,800,0,0,25,0.55,0.88,0.85,0.79,0.63,0.55,0.48\n")

    lut = load_legacy_lut(csv)

    assert isinstance(lut, SpectralLUT) and lut.size == 1
    assert lut.params['black_carbon'][0] == 0 and lut.params['solzen'][0] == 25
    assert lut.params['bba'][0] == pytest.approx(0.55)
    assert lut.band_albedo['nir_red'][0] == pytest.approx(0.48)


@pytest.mark.parametrize("surface, emulator", [("ice", "glacier_ice_generic"),
                                                ("snow", "snow_generic")])
def test_generic_emulators_cover_the_repository_grids(surface, emulator):
    """Each emulator of the repository takes exactly the parameters of its grid, within bounds."""
    config = InversionConfig.from_yaml(data.path("inversion", f"{surface}_lut.yaml"))
    model = BioSNICAREmulator.from_file(data.path("inversion", "emulators", f"{emulator}.npz"),
                                        config.fixed_params)
    assert set(model.parameter_names) == {*config.grid, 'solzen'}
    for name, (low, high, _) in config.grid.items():
        assert model.bounds[name][0] <= low and high <= model.bounds[name][1]

    spectra = model.spectra({**{name: low for name, (low, _, _) in config.grid.items()},
                             'solzen': 10.0})
    assert np.all((spectra >= 0) & (spectra <= 1))


def test_snow_configuration_has_no_ice_parameter():
    """Snow grid: grain radius and impurities; the density is built into the emulator."""
    config = InversionConfig.from_yaml(data.path("inversion", "snow_lut.yaml"))
    assert set(config.grid) == {'rds', 'black_carbon', 'dust'}
    assert config.fixed_params['direct'] == 1


def test_inversion_config_of_repository():
    """The repository configuration fixes the direct beam."""
    config = InversionConfig.from_yaml(data.path("inversion", "ice_lut.yaml"))

    assert config.fixed_params['direct'] == 1
    assert 'solzen' not in config.grid
    assert len(parameter_grid(config.grid)['rds']) == 50 * 14 * 26 * 41


def test_select_rows_closest_value():
    """Slices a multi-SZA table at the tabulated value closest to the image SZA."""
    lut = SpectralLUT(params={'solzen': np.array([25.0, 25.0, 30.0]), 'a': np.array([1., 2., 3.])},
                      band_albedo={'vis': np.array([0.1, 0.2, 0.3])})

    sub = select_rows(lut, 'solzen', 28.4)

    np.testing.assert_array_equal(sub.params['a'], [3.0])
    assert sub.metadata['selected_solzen'] == 30.0


# ==============================================================================
# TESTS: INVERSION
# ==============================================================================

@pytest.fixture
def two_band_lut():
    """Grid of linear spectra seen through two box channels (centres 0.45 and 0.80 µm)."""
    model = BioSNICAREmulator(FakeEmulator(), fixed_params={'direct': 1})
    rsr = {'vis': box_rsr(0.40, 0.50), 'nir': box_rsr(0.69, 0.91)}
    grid = parameter_grid({'a': (0.5, 0.9, 5), 'b': (0.1, 0.5, 5), 'solzen': (30, 30, 1)})
    return build_lut(model, grid, rsr)


def test_valid_spectra():
    spectra = np.array([[0.2, 0.3], [0.0, 0.3], [0.2, 1.2], [np.nan, 0.3], [0.2, 1.0]])
    np.testing.assert_array_equal(valid_spectra(spectra), [True, False, False, False, True])


def test_lut_inversion_recovers_table_rows(two_band_lut):
    """Spectra taken from the table are inverted to their own parameters, with zero misfit."""
    rows = np.array([[3, 17], [24, 0]])
    albedo = {band: values[rows] for band, values in two_band_lut.band_albedo.items()}

    result = LUTInversion(two_band_lut, ['vis', 'nir']).invert(albedo)

    np.testing.assert_array_equal(result.lut_index, rows)
    np.testing.assert_allclose(result.params['a'], two_band_lut.params['a'][rows])
    np.testing.assert_allclose(result.params['b'], two_band_lut.params['b'][rows])
    np.testing.assert_allclose(result.rmse, 0.0, atol=1e-12)


def test_lut_inversion_skips_invalid_pixels(two_band_lut):
    """Pixels with a missing or out-of-range band are not inverted."""
    albedo = {'vis': np.array([0.5, np.nan, 0.5]), 'nir': np.array([0.4, 0.4, 1.3])}

    result = LUTInversion(two_band_lut, ['vis', 'nir']).invert(albedo)

    np.testing.assert_array_equal(result.inverted, [True, False, False])
    assert np.isnan(result.params['a'][1]) and np.isnan(result.rmse[2])


def test_lut_inversion_ignores_excluded_band(two_band_lut):
    """A band left out of the inversion neither drives nor masks the match."""
    row = 12
    albedo = {'vis': np.array([two_band_lut.band_albedo['vis'][row]]), 'nir': np.array([np.nan])}

    result = LUTInversion(two_band_lut, ['vis']).invert(albedo)

    assert result.inverted[0]
    assert result.params['a'][0] == pytest.approx(
        two_band_lut.params['a'][result.lut_index[0]])
    assert result.bands == ('vis',)


def test_band_uncertainty_weights_the_search():
    """A noisy band (large uncertainty) counts less in the nearest-neighbour distance."""
    lut = SpectralLUT(params={'id': np.array([0.0, 1.0])},
                      band_albedo={'b1': np.array([0.30, 0.25]), 'b2': np.array([0.50, 0.58])})
    observed = {'b1': np.array([0.30]), 'b2': np.array([0.58])}

    unweighted = LUTInversion(lut, ['b1', 'b2']).invert(observed)
    weighted = LUTInversion(lut, ['b1', 'b2'], band_uncertainty={'b1': 0.01, 'b2': 1.0}).invert(observed)

    # Unweighted: row 1 (distance 0.05) is closer than row 0 (distance 0.08)
    assert unweighted.params['id'][0] == 1.0
    # Weighted: the 0.05 mismatch on the trusted band b1 now outweighs the 0.08 one on b2
    assert weighted.params['id'][0] == 0.0


def test_lut_inversion_rejects_unknown_band(two_band_lut):
    with pytest.raises(ValueError, match="missing"):
        LUTInversion(two_band_lut, ['vis', 'nir_green'])


def test_build_image_lut_at_exact_sun_zenith(tmp_path):
    """The per-image LUT uses the configured grid and the exact solar zenith."""
    model = BioSNICAREmulator(FakeEmulator(), fixed_params={'direct': 1})
    config = InversionConfig(grid={'a': [0.5, 0.9, 3], 'b': [0.1, 0.3, 2]})

    lut = build_image_lut(model, config, {'vis': box_rsr(0.40, 0.50)}, sun_zenith=37.4)

    assert lut.size == 6
    np.testing.assert_allclose(lut.params['solzen'], 37.4)
    assert lut.metadata['solzen'] == 37.4


# ==============================================================================
# TESTS: BROADBAND ALBEDO
# ==============================================================================

from pam.inversion.broadband import broadband_albedo, lut_row_spectra
from pam.inversion.retrieval import InversionResult


def _result(lut_index):
    lut_index = np.asarray(lut_index)
    return InversionResult(params={}, rmse=np.zeros(lut_index.shape), lut_index=lut_index,
                           bands=('vis',))


def test_lut_row_spectra_ignores_non_model_columns(model):
    """A stored column such as the former 'bba' is not passed to the forward model."""
    lut = SpectralLUT(params={'a': np.array([0.5, 0.8]), 'b': np.array([0.1, 0.2]),
                              'solzen': np.array([30.0, 30.0]), 'bba': np.array([0.3, 0.4])},
                      band_albedo={})

    spectra = lut_row_spectra(model, lut, [1])

    np.testing.assert_allclose(spectra[0], 0.8 - 0.2 * BIOSNICAR_WAVELENGTHS)


def test_broadband_albedo_single_spectrum(model, two_band_lut):
    """Option (b): with a flat irradiance over 0.4-0.6 µm, BBA = albedo at 0.5 µm."""
    wavelengths = np.arange(0.40, 0.601, 0.01)
    rows = np.array([[3, -1], [17, 3]])

    bba = broadband_albedo(model, two_band_lut, _result(rows), wavelengths, np.ones(wavelengths.size))

    a, b = two_band_lut.params['a'], two_band_lut.params['b']
    np.testing.assert_allclose(bba[0, 0], a[3] - b[3] * 0.5)
    np.testing.assert_allclose(bba[1, 0], a[17] - b[17] * 0.5)
    assert np.isnan(bba[0, 1])


def test_broadband_albedo_per_pixel_irradiance(model, two_band_lut):
    """Option (a): each pixel uses its own irradiance spectrum."""
    wavelengths = np.array([0.4, 0.6])
    rows = np.array([3, 3])
    irradiance = np.array([[1.0, 0.0], [0.0, 1.0]])  # all light at 0.4 µm, then at 0.6 µm

    bba = broadband_albedo(model, two_band_lut, _result(rows), wavelengths, irradiance)

    a, b = two_band_lut.params['a'][3], two_band_lut.params['b'][3]
    np.testing.assert_allclose(bba, [a - b * 0.4, a - b * 0.6])


def test_broadband_albedo_rejects_mismatched_irradiance_map(model, two_band_lut):
    with pytest.raises(ValueError, match="does not match"):
        broadband_albedo(model, two_band_lut, _result([3, 3]), [0.4, 0.6], np.ones((3, 2)))


def test_effective_wavelengths_of_box_band():
    """A box channel has its effective wavelength at the box centre and the box as extent."""
    # Box edges between grid nodes: the box covers nodes 0.695 ... 0.905
    positions = effective_wavelengths(BIOSNICAR_WAVELENGTHS, {'nir': box_rsr(0.69, 0.91)})

    centre, start, end = positions['nir']
    assert centre == pytest.approx(0.80)
    assert (start, end) == pytest.approx((0.695, 0.905))


def test_effective_wavelength_shifted_by_irradiance():
    """More light at the start of the channel moves its effective wavelength there."""
    wl = BIOSNICAR_WAVELENGTHS
    irradiance = np.where(wl < 0.80, 2.0, 1.0)

    centre = effective_wavelengths(wl, {'nir': box_rsr(0.69, 0.91)}, irradiance)['nir'][0]

    assert centre < 0.80
