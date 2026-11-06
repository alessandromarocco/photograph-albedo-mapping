"""
Configuration structures for PAM.
"""
from dataclasses import dataclass, replace, field
from typing import Optional, Dict
import yaml
import numpy as np

@dataclass
class BandConfig:
    """Holds radiometric and spectral properties for a single camera band."""
    wavelength: float
    min_val: int
    max_val: int
    gain: float
    offset: float
    transmitivity: float

    def update(self, **kwargs):
        """
        Updates specific attributes of the band configuration in-place.
        """
        new_instance = replace(self, **kwargs)
        self.__dict__.update(new_instance.__dict__)

@dataclass
class CameraConfig:
    """Unified configuration for a camera's physical and spectral properties."""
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

    @classmethod
    def from_yaml(cls, path):
        with open(path, 'r') as stream:
            data = yaml.safe_load(stream)
            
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
        
        return cls(**data)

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
    """Configuration class for SBDART atmospheric modeling parameters."""
    pollution: str
    pressure: float
    temperature: float
    relative_humidity: float
    angstroms_exponent: float
    atmosphere: str
    lower_limit: float
    upper_limit: float
    resolution: float

    @classmethod
    def from_yaml(cls, path):
        with open(path, 'r') as stream:
            data = yaml.safe_load(stream)
        return cls(**data)
    
    def update(self, **kwargs):
        """
        Updates specific attributes of the configuration in-place.
        Example: atm_config.update(pressure=540.0, temperature=4.2)
        """
        new_instance = replace(self, **kwargs)
        self.__dict__.update(new_instance.__dict__)


@dataclass
class InversionConfig:
    """Configuration of the spectral inversion: LUT parameter grid and bands used."""
    grid: Dict[str, list]          # Parameter name -> [min, max, number of values]
    fixed_params: Dict[str, float] = field(default_factory=dict)
    inversion_bands: list = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path):
        with open(path, 'r') as stream:
            data = yaml.safe_load(stream)
        return cls(**data)

    def update(self, **kwargs):
        """Updates specific attributes of the configuration in-place."""
        new_instance = replace(self, **kwargs)
        self.__dict__.update(new_instance.__dict__)
    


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