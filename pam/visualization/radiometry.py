"""
Visualization tools for radiometric calibration and spectral response.
"""

import numpy as np
import matplotlib.pyplot as plt

def _get_band_color(band_name):
    """Helper function to assign consistent colors based on band names."""
    name = band_name.lower()
    if 'blue' in name and 'nir' not in name: return '#1f77b4'  # Standard Blue
    if 'green' in name and 'nir' not in name: return '#2ca02c' # Standard Green
    if 'red' in name and 'nir' not in name: return '#d62728'   # Standard Red
    if 'blue' in name and 'nir' in name: return '#17becf'      # Cyan/Light Blue
    if 'green' in name and 'nir' in name: return '#8c564b'     # Brown/Olive
    if 'red' in name and 'nir' in name: return '#9467bd'       # Dark Red/Purple
    return '#7f7f7f' # Default Gray


def plot_rsr(rsr, wl_min=0.35, wl_max=1.0, step=0.005):
    """
    Plots the Relative Spectral Response (RSR) curves of the camera channels.
    
    Args:
        rsr (dict): Band name -> RSR interpolation function (pam.radiometry.calibration.load_rsr).
        wl_min (float): Minimum wavelength to plot in micrometers.
        wl_max (float): Maximum wavelength to plot in micrometers.
        step (float): Resolution of the x-axis.
    """
    wls = np.arange(wl_min, wl_max, step)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for band_name, interp_func in rsr.items():
        rsr_vals = interp_func(wls)
        color = _get_band_color(band_name)
        
        # Plot the main curve
        ax.plot(wls, rsr_vals, label=band_name, color=color, linewidth=2.5)
        
        # Fill the area under the curve for better readability
        ax.fill_between(wls, 0, rsr_vals, alpha=0.15, color=color)

    ax.set_title("Camera Relative Spectral Responses (RSR)", fontsize=14, fontweight='bold')
    ax.set_xlabel("Wavelength (µm)", fontsize=12)
    ax.set_ylabel("Normalized Response", fontsize=12)
    ax.set_xlim(wl_min, wl_max)
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper right', framealpha=0.9)
    
    plt.tight_layout()
    plt.show()


def plot_calibration_lines(bands):
    """
    Plots the radiometric calibration regressions (DN to Radiance), 
    highlighting the valid dynamic range bounds and coefficient values in the legend.
    
    Args:
        bands (dict): Band name -> BandConfig (e.g. merged `CameraConfig.bands` of both cameras).
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # DN axis up to the largest valid DN (sensor units of the RAW development)
    x_max = 1.1 * max(c.max_val for c in bands.values())
    x_full = np.linspace(0, x_max, 1000)
    
    for band_name, config in bands.items():
        color = _get_band_color(band_name)
        
        # 1. Calculate and plot the theoretical full line (faded)
        y_full = (config.gain * x_full) - config.offset
        ax.plot(x_full, y_full, linestyle=':', color=color, alpha=0.4)
        
        # 2. Extract and plot the strictly valid bounds (solid)
        x_valid = np.linspace(config.min_val, config.max_val, 500)
        y_valid = (config.gain * x_valid) - config.offset
        
        # Embed the calibration equation directly into the legend label
        legend_label = f"{band_name} (gain: {config.gain:.5f}, offset: {config.offset:.1f})"
        ax.plot(x_valid, y_valid, label=legend_label, color=color, linewidth=3)

    ax.set_title("Radiometric Calibration: Digital Number to Radiance", fontsize=14, fontweight='bold')
    ax.set_xlabel("Digital Number (DN)", fontsize=12)
    ax.set_ylabel(r"Radiance ($W \cdot m^{-2} \cdot sr^{-1} \cdot \mu m^{-1}$)", fontsize=12)
    ax.set_xlim(0, x_max)
    
    # Set y-limit slightly below 0 for aesthetics based on the lowest valid radiance
    bottom_y = min([(c.gain * c.min_val) - c.offset for c in bands.values()])
    ax.set_ylim(bottom_y * 1.1, None)
    
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.legend(loc='upper left', framealpha=0.9, fontsize=10)
    
    plt.tight_layout()
    plt.show()