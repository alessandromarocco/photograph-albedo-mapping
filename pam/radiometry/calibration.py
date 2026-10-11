"""
Radiometric converter module for Photograph Albedo Mapping (PAM).
"""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

class RadiometricConverter:
    """
    Converts raw Digital Numbers (DN) from a ProjectedStack into radiance 
    and ultimately reflectance, accounting for camera channels' response and glass transmitivity.
    
    Attributes:
        band_configs (dict): Maps band names (str) to their BandConfig objects containing 
                             gain, offset, transmitivity, and valid bounds.
        rsr_interp_funcs (dict): Maps band names (str) to scipy.interpolate.interp1d functions 
                                 representing the normalized Relative Spectral Response (RSR).
    """
    
    def __init__(self):
        """Initializes empty dictionaries to hold calibration data for multiple cameras."""
        self.band_configs = {}
        self.rsr_interp_funcs = {}

    def add_camera_calibration(self, config):
        """
        Ingests a CameraConfig, extracts band metadata, and prepares RSR interpolators.
        
        Reads the associated Relative Spectral Response (RSR) CSV file, normalizes the 
        curve by its area, and creates a continuous interpolation function for each band.
        
        Args:
            config (CameraConfig): Configuration object containing the `rsr_file` path 
                                   and a dictionary of `BandConfig` objects.
        """
        rsr_df = pd.read_csv(config.rsr_file)
        
        for band_name, band_cfg in config.bands.items():
            self.band_configs[band_name] = band_cfg
            
            # Determine the CSV column name: 
            # If the CSV header has 'vis_blue', it uses it. If it only has 'blue', it falls back to that.
            csv_col = band_name if band_name in rsr_df.columns else band_name.split('_')[-1]
            
            area = np.trapezoid(rsr_df[csv_col], rsr_df['wavelength'])
            rsr_norm = rsr_df[csv_col] / area
            
            self.rsr_interp_funcs[band_name] = interp1d(
                rsr_df['wavelength'], rsr_norm, bounds_error=False, fill_value=0.0
            )

    def compute_convolved_irradiance(self, e_global_map, wl_list):
        """
        Convolves the simulated atmospheric irradiance with the stored Response Functions.

        Computes the effective irradiance for each band by weighting the incoming
        spectral irradiance by the camera's Relative Spectral Response (RSR):

        E_band = Integral(E * RSR) / Integral(RSR)

        Args:
            e_global_map (numpy.ndarray): Topographically corrected global spectral irradiance,
                                          shape (rows, cols, wavelengths), as returned by
                                          `AtmosphericEngine.get_global_irradiance`.
            wl_list (array-like): 1D array of wavelengths (µm) corresponding to the last
                                  axis of `e_global_map`.

        Returns:
            dict: A dictionary mapping band names (str) to their 2D effective irradiance
                  arrays (numpy.ndarray) of shape (rows, cols).
        """
        wl = np.asarray(wl_list, dtype=float)
        e_bands = {}

        for tag, interp_func in self.rsr_interp_funcs.items():
            # Shape (wavelengths,): broadcasts on the last axis of the irradiance map
            rsr_vals = interp_func(wl)

            # Numerator: Integrate (RSR * Irradiance map) over wavelengths
            num = np.trapezoid(e_global_map * rsr_vals, wl, axis=-1)
            # Denominator: Integrate RSR over wavelengths
            den = np.trapezoid(rsr_vals, wl)

            e_bands[tag] = num / den

        return e_bands

    def compute_reflectance(self, open_stack, e_bands):
        """
        Converts a ProjectedStack's DNs to Radiance, applies transmitivity, 
        and divides by incident irradiance to yield Reflectance.
        
        The final reflectance calculation is:
        
        Reflectance = (pi * L * tau) / E_band
        
        where L is the calculated radiance and tau is the glass transmitivity.
        
        Args:
            open_stack (ProjectedStack): An object containing the georeferenced camera data 
                                         with a `get_channel_data` method.
            e_bands (dict): The convolved global irradiance dictionary returned by
                            `compute_convolved_irradiance`.
                               
        Returns:
            dict: A dictionary mapping band names (str) to their final 2D reflectance 
                  arrays (numpy.ndarray). Pixels outside the valid DN range are set to np.nan.
        """
        reflectance_bands = {}
        
        for band_name, params in self.band_configs.items():
            # DN to Radiance
            raw_data = np.array(open_stack.get_channel_data(params.wavelength), dtype=float)
            rad_data = (params.gain * raw_data) - params.offset

            # Mask invalid pixels
            mask = (raw_data > params.min_val) & (raw_data < params.max_val)
            rad_data[~mask] = np.nan

            # Glass Transmitivity correction
            rad_glass = rad_data * params.transmitivity

            # Radiance to Reflectance
            reflectance_bands[band_name] = (np.pi * rad_glass) / e_bands[band_name]
            
        return reflectance_bands