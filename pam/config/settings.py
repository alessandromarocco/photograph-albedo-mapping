"""
Configuration structures for PAM.
"""
from dataclasses import dataclass, replace, field
from pathlib import Path
from typing import Optional, Dict
import yaml
import numpy as np

from pam import data as pam_data


def _resolve(path, base_dir):
    """Resolves a path relative to a base directory (absolute paths and ~ are kept)."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else (Path(base_dir) / path).resolve()

RAW_CHANNELS = ("red", "green", "blue")


@dataclass
class BandConfig:
    """
    Holds radiometric and spectral properties for a single camera band.

    `raw_channel` is the Bayer pixel colour ('red', 'green', 'blue') the band is read from
    in the RAW file. It is explicit because band names follow wavelength, not the Bayer
    filter: on the modified NIR camera, the Bayer blue pixel is the longest-wavelength
    channel (nir_red) and the Bayer red pixel the shortest (nir_blue). The calibration
    (min_val, max_val, gain, offset) applies to the digital numbers of that pixel.

    `transmitivity` is the transmittance (0 to 1) of the protective glass in front of the camera
    on site, 1.0 without glass. It depends on the installation, not on the calibration, which
    is made without glass.

    A band without calibration (min_val, max_val, gain, offset left to None) can be
    georeferenced but not converted into radiance.
    """
    wavelength: float
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    gain: Optional[float] = None
    offset: Optional[float] = None
    transmitivity: float = 1.0
    raw_channel: Optional[str] = None

    def __post_init__(self):
        if self.raw_channel is not None and self.raw_channel not in RAW_CHANNELS:
            raise ValueError(f"raw_channel must be one of {RAW_CHANNELS}, got {self.raw_channel!r}.")

    def update(self, **kwargs):
        """
        Updates specific attributes of the band configuration in-place.
        """
        new_instance = replace(self, **kwargs)
        self.__dict__.update(new_instance.__dict__)


def _read_yaml(path):
    """Reads a YAML mapping, refusing the `<...>` values left from a template."""
    with open(path, 'r') as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not a YAML mapping.")
    placeholders = list(_placeholders(data))
    if placeholders:
        raise ValueError(f"{path}: template values to replace: {', '.join(placeholders)}.")
    return data


def _placeholders(value, key=''):
    """Keys of the template values ('<...>' strings) of a YAML tree."""
    if isinstance(value, dict):
        for name, item in value.items():
            yield from _placeholders(item, f"{key}.{name}" if key else str(name))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _placeholders(item, f"{key}[{i}]")
    elif isinstance(value, str) and value.strip().startswith('<') and value.strip().endswith('>'):
        yield key


def _load_yaml(path, required, optional=()):
    """Reads a YAML mapping and checks its keys."""
    data = _read_yaml(path)
    _check_keys(data, required, optional, path)
    return data


def _check_keys(data, required, optional, where):
    missing = [key for key in required if data.get(key) is None]
    unknown = [key for key in data if key not in (*required, *optional)]
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}.")


@dataclass
class InstrumentConfig:
    """
    A camera body: what follows it from site to site (sensor, spectral response, bands).

    The spectral response and the calibrations are measured on one body, identified by its
    serial number (EXIF). The bands have no calibration here: it depends on the exposure
    setting (`RadiometricCalibration`).
    """
    model: str
    fwidth: float                    # Sensor width (m)
    fheight: float                   # Sensor height (m)
    rsr_file: str                    # RSR CSV, relative to the instrument file
    bands: Dict[str, BandConfig]     # Band name -> raw_channel and wavelength
    serial: Optional[str] = None     # Body serial number, as in the EXIF

    @classmethod
    def from_yaml(cls, path):
        data = _load_yaml(path, required=('model', 'fwidth', 'fheight', 'rsr_file', 'bands'),
                          optional=('serial',))
        for name, band in data['bands'].items():
            _check_keys(band, ('raw_channel', 'wavelength'), (), f"{path}, band {name}")
        data['bands'] = {name: BandConfig(**band) for name, band in data['bands'].items()}
        data['rsr_file'] = str(_resolve(data['rsr_file'], Path(path).parent))
        if data.get('serial') is not None:
            data['serial'] = str(data['serial'])
        return cls(**data)


@dataclass
class RadiometricCalibration:
    """
    Radiometric calibration of one camera body at one exposure setting (report Eq. 4.5).

    The file is the one written by `pam_spectralon`, used as it is: a `metadata` block
    (provenance) and, per band, `gain`, `offset`, `min_val` and `max_val`.
    """
    bands: Dict[str, Dict[str, float]]       # Band name -> gain, offset, min_val, max_val
    camera_serial: Optional[str] = None
    exposure_setting: Optional[str] = None   # e.g. 'ISO 200, 1/640 s, f/8, 24 mm'

    KEYS = ('gain', 'offset', 'min_val', 'max_val')

    @classmethod
    def from_yaml(cls, path):
        data = _load_yaml(path, required=('metadata', 'bands'))
        serial, setting = (data['metadata'].get(key) for key in ('camera_serial',
                                                                 'exposure_setting'))
        if setting is None:
            raise ValueError(f"{path}: no exposure_setting in the metadata.")
        bands = {}
        for name, band in data['bands'].items():
            # The fit statistics of the file (r2, rmse...) are not used
            values = {key: band.get(key) for key in cls.KEYS}
            _check_keys(values, cls.KEYS, (), f"{path}, band {name}")
            bands[name] = values
        return cls(bands, None if serial is None else str(serial), setting)


INSTALLATION_KEYS = ('camera_id', 'instrument', 'utc_offset', 'focallength', 'pose')
POSE_KEYS = ('obscoords', 'tgtcoords', 'roll')


@dataclass
class CameraConfig:
    """
    Complete configuration of a camera on a site.

    `from_yaml` reads an **installation** file: one camera on one site, as long as nothing
    changes (body, pose, exposure setting, clock). It names the two other files:

    - `instrument`: the camera body (`InstrumentConfig`);
    - `calibration` (optional, not needed for georeferencing): the radiometric calibration of
      this body at the exposure setting used on site (`RadiometricCalibration`).

    `serial` and `exposure_setting` are those of the calibration: `pam.pipeline.georeference`
    checks them against the EXIF of every photograph.

    The former single-file format (everything in one YAML) is still read; it has no such check.
    """
    camera_id: str
    obscoords: np.ndarray #Is needed for both Georeferencing or Albedo papping

    # Offset of the camera clock from UTC in hours (EXIF times are camera clock times)
    utc_offset: Optional[float] = None

    # Part 1 (Georeferencing) parameters that can be optional
    tgtcoords: Optional[np.ndarray] = None
    roll: Optional[float] = None
    focallength: Optional[float] = None
    fwidth: Optional[int] = None
    fheight: Optional[int] = None
    
    # Part 2 (Albedo mapping) that can be optionnal
    rsr_file: Optional[str] = None
    bands: Dict[str, BandConfig] = field(default_factory=dict)

    # Expected in the EXIF of the photographs (None: not checked)
    serial: Optional[str] = None
    exposure_setting: Optional[str] = None

    @classmethod
    def from_yaml(cls, path):
        data = _read_yaml(path)

        if 'instrument' in data:
            return cls._from_installation(data, path)

        # Convert coordinates to numpy arrays safely ONLY if they were provided
        if 'obscoords' in data:
            data['obscoords'] = np.array(data['obscoords'], dtype=np.double)
        if 'tgtcoords' in data:
            data['tgtcoords'] = np.array(data['tgtcoords'], dtype=np.double)
        
        # Parse the nested band dictionaries into BandConfig objects ONLY if they exist
        parsed_bands = {}
        for band_name, band_data in data.get('bands', {}).items():
            parsed_bands[band_name] = BandConfig(**band_data)
        data['bands'] = parsed_bands

        # The RSR file path is relative to the configuration file
        if data.get('rsr_file'):
            data['rsr_file'] = str(_resolve(data['rsr_file'], Path(path).parent))

        return cls(**data)

    @classmethod
    def _from_installation(cls, data, path):
        """Assembles an installation with its instrument and its calibration."""
        _check_keys(data, INSTALLATION_KEYS, ('calibration', 'glass_transmittance'), path)
        _check_keys(data['pose'], POSE_KEYS, (), f"{path}, pose")

        base_dir = Path(path).parent
        instrument = InstrumentConfig.from_yaml(_resolve(data['instrument'], base_dir))
        bands, exposure_setting = instrument.bands, None

        if data.get('calibration') is not None:
            calibration = RadiometricCalibration.from_yaml(
                _resolve(data['calibration'], base_dir))
            if calibration.camera_serial != instrument.serial:
                raise ValueError(f"{path}: the calibration is for body "
                                 f"{calibration.camera_serial}, not {instrument.serial}.")
            if set(calibration.bands) != set(bands):
                raise ValueError(f"{path}: calibrated bands {sorted(calibration.bands)}, "
                                 f"instrument bands {sorted(bands)}.")
            # Required: a forgotten glass would silently lower the albedo
            glass = data.get('glass_transmittance')
            if glass is None:
                raise ValueError(f"{path}: glass_transmittance is missing (1.0 without glass).")
            if not isinstance(glass, dict):
                glass = dict.fromkeys(bands, glass)
            _check_keys(glass, tuple(bands), (), f"{path}, glass_transmittance")
            if not all(0 < value <= 1 for value in glass.values()):
                raise ValueError(f"{path}: glass_transmittance must be in ]0, 1], got {glass}.")

            bands = {name: replace(band, transmitivity=glass[name], **calibration.bands[name])
                     for name, band in bands.items()}
            exposure_setting = calibration.exposure_setting

        pose = data['pose']
        return cls(
            camera_id=data['camera_id'],
            obscoords=np.array(pose['obscoords'], dtype=np.double),
            utc_offset=data['utc_offset'],
            tgtcoords=np.array(pose['tgtcoords'], dtype=np.double),
            roll=pose['roll'],
            focallength=data['focallength'],
            fwidth=instrument.fwidth,
            fheight=instrument.fheight,
            rsr_file=instrument.rsr_file,
            bands=bands,
            serial=instrument.serial,
            exposure_setting=exposure_setting,
        )

    def update(self, **kwargs):
        """Updates specific attributes of the camera configuration in-place."""
        if 'obscoords' in kwargs and not isinstance(kwargs['obscoords'], np.ndarray):
            kwargs['obscoords'] = np.array(kwargs['obscoords'], dtype=np.double)
        if 'tgtcoords' in kwargs and not isinstance(kwargs['tgtcoords'], np.ndarray):
            kwargs['tgtcoords'] = np.array(kwargs['tgtcoords'], dtype=np.double)

        new_instance = replace(self, **kwargs)
        self.__dict__.update(new_instance.__dict__)


@dataclass
class AtmosphereConfig:
    """
    Configuration class for SBDART atmospheric modeling parameters.

    `pressure` (hPa) is optional: by default, the ground pressure is the standard atmosphere
    pressure at each elevation. Give it only for a single site (e.g. a measured pressure): it
    is then used as it is, whatever the elevation.
    """
    pollution: str
    temperature: float
    relative_humidity: float
    angstroms_exponent: float
    atmosphere: str
    lower_limit: float
    upper_limit: float
    resolution: float
    pressure: Optional[float] = None

    @classmethod
    def from_yaml(cls, path):
        return cls(**_read_yaml(path))
    
    def update(self, **kwargs):
        """
        Updates specific attributes of the configuration in-place.
        Example: atm_config.update(pressure=540.0, temperature=4.2)
        """
        new_instance = replace(self, **kwargs)
        self.__dict__.update(new_instance.__dict__)


@dataclass
class InversionConfig:
    """Configuration of the spectral inversion: LUT parameter grid."""
    grid: Dict[str, list]          # Parameter name -> [min, max, number of values]
    fixed_params: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path):
        return cls(**_read_yaml(path))

    def update(self, **kwargs):
        """Updates specific attributes of the configuration in-place."""
        new_instance = replace(self, **kwargs)
        self.__dict__.update(new_instance.__dict__)


@dataclass
class ProcessingConfig:
    """
    Configuration of a processing run (one site and campaign): input files and options.

    Paths are relative to the configuration file. The DEM, the cameras and the atmosphere are
    those of the site. The anisotropy coefficients, the LUT grid and the BioSNICAR emulator
    default to the generic data of `pam` (`pam/data/`) for the surface; a site emulator
    (`pam_emulator`) is advised.
    """
    dem: Path                        # DEM GeoTIFF
    cameras: Dict[str, Path]         # Camera name ('vis', 'nir') -> installation YAML (CameraConfig)
    atmosphere: Path                 # AtmosphereConfig YAML (SBDART)
    anisotropy_coefficients: Optional[Path] = None   # Ren et al. (2021) coefficient CSV
    inversion: Optional[Path] = None                 # InversionConfig YAML
    emulator: Optional[Path] = None                  # BioSNICAR emulator .npz
    irradiance_mode: str = "pixel"   # BBA irradiance: 'pixel' (topographic) or 'flat'
    surface: str = "ice"             # Surface class of all pixels: 'ice' or 'snow'
    inversion_bands: Optional[list] = None   # Bands used in the inversion (default: all)

    GENERIC_EMULATORS = {"ice": "glacier_ice_generic.npz", "snow": "snow_generic.npz"}

    def __post_init__(self):
        if self.irradiance_mode not in ('pixel', 'flat'):
            raise ValueError(f"irradiance_mode must be 'pixel' or 'flat', not '{self.irradiance_mode}'.")
        if self.surface not in ('ice', 'snow'):
            raise ValueError(f"surface must be 'ice' or 'snow', not '{self.surface}'.")
        if self.anisotropy_coefficients is None:
            self.anisotropy_coefficients = pam_data.path("anisotropy", "ren2021_coefficients.csv")
        if self.inversion is None:
            self.inversion = pam_data.path("inversion", f"{self.surface}_lut.yaml")
        if self.emulator is None:
            self.emulator = pam_data.path("inversion", "emulators",
                                          self.GENERIC_EMULATORS[self.surface])

    @classmethod
    def from_yaml(cls, path):
        data = _read_yaml(path)

        base_dir = Path(path).parent
        for key in ('dem', 'atmosphere', 'anisotropy_coefficients', 'inversion', 'emulator'):
            if data.get(key) is not None:
                data[key] = _resolve(data[key], base_dir)
        data['cameras'] = {name: _resolve(p, base_dir) for name, p in data['cameras'].items()}

        return cls(**data)



# @dataclass
# class GeorefConfig:
#     imgfname: str
#     demfname: str
#     visfname: str
#     IDcam : str
#     obscoords: np.ndarray
#     tgtcoords: np.ndarray
#     focallength: float
#     roll: float
#     fwidth: float
#     fheight: float
#     channels: dict

#     @classmethod
#     def from_yaml(cls, path):
#         with open(path, 'r') as stream:
#             data = yaml.safe_load(stream)
        
#         data['obscoords'] = np.array(data['obscoords'])
#         data['tgtcoords'] = np.array(data['tgtcoords'])
#         data['channels'] = dict(zip(["red_" + data["IDcam"], "green_" + data["IDcam"], "blue_" + data["IDcam"]], np.array(data['channels'])))
        
#         return cls(**data)
    
#     def update(self, **kwargs):
#         """
#         Update specific attributes
#         Exemple : config.update(roll=2.5, focallength=35.0)
#         """
#         if 'obscoords' in kwargs and not isinstance(kwargs['obscoords'], np.ndarray):
#             kwargs['obscoords'] = np.array(kwargs['obscoords'])
#         if 'tgtcoords' in kwargs and not isinstance(kwargs['tgtcoords'], np.ndarray):
#             kwargs['tgtcoords'] = np.array(kwargs['tgtcoords'])

#         new_instance = replace(self, **kwargs)
#         self.__dict__.update(new_instance.__dict__)

#     def to_yaml(self, path): 
#         """Save the GeorefConfig into a georefsettings.yml"""
#         channels_list = [
#             float(self.channels[f"red_{self.IDcam}"]),
#             float(self.channels[f"green_{self.IDcam}"]),
#             float(self.channels[f"blue_{self.IDcam}"])
#         ]
        
#         data = {
#             'demfname': self.demfname,
#             'visfname': self.visfname,
#             'imgfname': self.imgfname,
#             'IDcam': self.IDcam,
#             'obscoords': self.obscoords.tolist(), 
#             'tgtcoords': self.tgtcoords.tolist(),
#             'fwidth': float(self.fwidth),
#             'fheight': float(self.fheight),
#             'focallength': float(self.focallength),
#             'roll': float(self.roll),
#             'channels': channels_list
#         }
        
#         with open(path, 'w') as stream:
#             # default_flow_style=False forces lists to use the block format (e.g., `- 0.600`)
#             # sort_keys=False prevents alphabetizing so it matches your specific order
#             yaml.safe_dump(data, stream, default_flow_style=False, sort_keys=False)