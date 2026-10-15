"""
Visualization tools for the anisotropy correction.
"""

import numpy as np
import matplotlib.pyplot as plt
from cmcrameri import cm

# Local application imports
from pam.radiometry.anisotropy import ObservationGeometry


def plot_correction_polar(model, wavelength, surface_class, sun_zenith_deg, sun_azimuth_deg=0.0,
                          slope_deg=0.0, aspect_deg=0.0, ax=None, cmap=cm.lapaz):
    """
    Polar plot of the anisotropy correction term f̃ over all viewing directions.

    The polar angle is the viewing azimuth (clockwise from North, North up) and the radius
    is the viewing zenith angle, for a fixed sun position and terrain orientation.

    Args:
        model: Anisotropy model with a `correction_term` method (e.g. Ren2021Model).
        wavelength (float): Wavelength in µm.
        surface_class (Surface): Surface class (e.g. Surface.ICE).
        sun_zenith_deg (float): Solar zenith angle in degrees.
        sun_azimuth_deg (float): Solar azimuth in degrees.
        slope_deg (float): Terrain slope in degrees.
        aspect_deg (float): Terrain aspect in degrees.
        ax (matplotlib.axes.Axes, optional): Polar axes to draw on.
        cmap (Colormap): Colormap of f̃.

    Returns:
        matplotlib.axes.Axes: The polar axes.
    """
    view_azimuth = np.radians(np.arange(0.0, 361.0, 2.0))
    view_zenith = np.radians(np.arange(0.0, 89.0, 1.0))
    azimuth_grid, zenith_grid = np.meshgrid(view_azimuth, view_zenith)

    geometry = ObservationGeometry(
        view_zenith=zenith_grid,
        view_azimuth=azimuth_grid,
        sun_zenith=np.radians(sun_zenith_deg),
        sun_azimuth=np.radians(sun_azimuth_deg),
        slope=np.radians(slope_deg),
        aspect=np.radians(aspect_deg),
    )
    surface = np.full(zenith_grid.shape, surface_class)
    f_tilde = model.correction_term(wavelength, geometry, surface)

    if ax is None:
        _, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=(5, 5))
    ax.set_theta_zero_location('N')
    ax.set_theta_direction(-1)

    mesh = ax.pcolormesh(azimuth_grid, np.degrees(zenith_grid), f_tilde, cmap=cmap, shading='auto')
    ax.plot(np.radians(sun_azimuth_deg), sun_zenith_deg, marker='*', color='gold',
            markersize=14, markeredgecolor='black', label='Sun')
    ax.set_rlim(0, 90)
    ax.set_title(f"{surface_class.name.lower()}, {wavelength * 1000:g} nm, "
                 f"θs = {sun_zenith_deg:g}°, slope {slope_deg:g}°, aspect {aspect_deg:g}°",
                 fontsize=10)
    plt.colorbar(mesh, ax=ax, shrink=0.75, pad=0.1, label="f̃")
    return ax
