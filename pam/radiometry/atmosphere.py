"""
Atmospheric modeling module using SBDART.
"""

import math
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
import atmosrt
from pvlib.solarposition import get_solarposition

# Local imports
from pam.geometry.topography import compute_slope_aspect, compute_sky_view

class AtmosphericEngine:
    """
    Handles SBDART atmospheric radiative transfer modeling and topographic illumination corrections.
    
    Attributes:
        config (AtmosphereConfig): Configuration object containing SBDART parameters 
                                   (e.g., pollution, pressure, limits, resolution).
    """
    
    def __init__(self, config):
        """
        Initializes the engine with the provided atmospheric configuration.
        
        Args:
            config (AtmosphereConfig): Object containing the atmospheric parameters.
        """
        self.config = config 

    def apply_irradiance_topo_correction(self, e_dir, e_dif, dem, dtime, lat_center, lon_center):
        """
        Applies a topographic correction to the irradiance maps based on slope, aspect, 
        sky-view factor, and solar position.
        
        The direct irradiance is corrected using the cosine of the illumination angle (i):
        
        cos(i) = cos(Z) * cos(S) + sin(Z) * sin(S) * cos(A - A_sun)
        
        where Z is the solar zenith, S is the terrain slope, A is the terrain aspect, 
        and A_sun is the solar azimuth.
        
        The diffuse irradiance is corrected using the sky-view factor ($V_{sky}$).
        
        Args:
            e_dir (numpy.ndarray): Direct spectral irradiance, shape (rows, cols, wavelengths).
            e_dif (numpy.ndarray): Diffuse spectral irradiance, shape (rows, cols, wavelengths).
            dem (DEM): The Digital Elevation Model object containing topographic data.
            dtime (str or datetime): Timestamp of the acquisition, formatted as "%Y:%m:%d %H:%M:%S".
            lat_center (float): Latitude at the center of the DEM in decimal degrees.
            lon_center (float): Longitude at the center of the DEM in decimal degrees.
            
        Returns:
            tuple: A tuple containing:
                - e_dir (numpy.ndarray): Topographically corrected direct irradiance.
                - e_dif (numpy.ndarray): Topographically corrected diffuse irradiance.
        """
        # Use our decoupled topography functions
        slope, aspect = compute_slope_aspect(dem)
        slope = slope[:, :, np.newaxis]
        aspect = aspect[:, :, np.newaxis]

        sky_view = compute_sky_view(dem)[:, :, np.newaxis]

        times = pd.to_datetime(dtime, format="%Y:%m:%d %H:%M:%S")

        # Retrieve solar position
        solpos = get_solarposition(times, lat_center, lon_center)
        solar_zenith = math.radians(solpos['apparent_zenith'].values[0])
        solar_azimuth = math.radians(solpos['azimuth'].values[0])

        # Compute cosine of illumination angle
        cos_i = np.cos(solar_zenith) * np.cos(slope) + np.sin(solar_zenith) * np.sin(slope) * np.cos(aspect - solar_azimuth)
        cos_i = np.maximum(cos_i, 0) # Ground does not 'see' the sun if negative

        # Apply topographic correction
        e_dir = e_dir * cos_i
        e_dif = e_dif * sky_view

        return e_dir, e_dif

    def get_incident_irradiance(self, dem, dtime):
        """
        Computes spatially resolved direct and diffuse spectral irradiance maps over a DEM 
        using the SBDART look-up table.
        
        Runs the SBDART model for a discrete set of elevations derived from the DEM, 
        interpolates the resulting spectra across the entire 2D spatial grid, and 
        finally applies topographic corrections.
        
        Args:
            dem (DEM): The georeferenced Digital Elevation Model.
            dtime (str): Timestamp of the photograph (e.g., "YYYY:MM:DD HH:MM:SS").
            
        Returns:
            tuple: A tuple containing:
                - e_dir_map (numpy.ndarray): 3D array of corrected direct irradiance
                                             (shape: rows, cols, wavelengths).
                - e_dif_map (numpy.ndarray): 3D array of corrected diffuse irradiance
                                             (shape: rows, cols, wavelengths).
                - wl_list (pandas.Index): 1D array of wavelengths corresponding to 
                                          the spectral bands.
        """
        alt_LUT = dem.get_look_up_table()
        X_center, Y_center = dem.get_center_coordinates()
        lon_center, lat_center = dem.convert_coordinates_to_lon_lat(X_center, Y_center)

        e_dir_list = []
        e_dif_list = []

        for elev in alt_LUT:
            model = atmosrt.SBdart(
                atmosrt.settings.pollution[self.config.pollution],
                pressure=self.config.pressure,
                temperature=self.config.temperature,
                relative_humidity=self.config.relative_humidity,
                angstroms_exponent=self.config.angstroms_exponent,
                atmosphere=self.config.atmosphere,
                elevation=elev,
                time=dtime,
                latitude=lat_center,
                longitude=lon_center, 
                lower_limit=self.config.lower_limit, 
                upper_limit=self.config.upper_limit, 
                resolution=self.config.resolution,
            ) 
            spec = model.spectrum()
            e_dir_list.append(spec['direct'])
            e_dif_list.append(spec['global'] - spec['direct'])

        wl_list = spec.index

        f_e_dir = interp1d(alt_LUT, e_dir_list, axis=0, kind='linear', fill_value="extrapolate")
        f_e_dif = interp1d(alt_LUT, e_dif_list, axis=0, kind='linear', fill_value="extrapolate")

        # Interpolating on the 2D DEM appends the spectral axis last: (rows, cols, wavelengths)
        e_dir_map = f_e_dir(dem.data)
        e_dif_map = f_e_dif(dem.data)

        e_dir_map, e_dif_map = self.apply_irradiance_topo_correction(
            e_dir_map, e_dif_map, dem, dtime, lat_center, lon_center
        )

        return e_dir_map, e_dif_map, wl_list

    def get_global_irradiance(self, dem, dtime):
        """
        Computes the topographically corrected global spectral irradiance over a DEM:

        E_global,topo = E_direct * cos(theta_sc) + E_diffuse * V_sky

        Args:
            dem (DEM): The georeferenced Digital Elevation Model.
            dtime (str): Timestamp of the photograph (e.g., "YYYY:MM:DD HH:MM:SS").

        Returns:
            tuple: A tuple containing:
                - e_global_map (numpy.ndarray): 3D array of corrected global irradiance
                                                (shape: rows, cols, wavelengths).
                - wl_list (pandas.Index): 1D array of wavelengths corresponding to
                                          the last axis of `e_global_map`.
        """
        e_dir_map, e_dif_map, wl_list = self.get_incident_irradiance(dem, dtime)
        return e_dir_map + e_dif_map, wl_list