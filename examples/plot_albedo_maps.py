"""
Albedo maps from a pair of photographs
======================================

Runs the whole processing chain on the example pair of the Zongo dataset (VIS and NIR
photographs taken on 2023-10-11) and shows its products: broadband albedo, spectral albedo
of the six camera channels, quality of the spectral inversion, and the fitted spectrum of one
pixel. The products are saved as a GeoTIFF that can be opened in a GIS (e.g. QGIS). The
analysis focuses on the bare-ice tongue of the glacier, given by an outline of the dataset.

The steps behind each product are detailed in the other examples (georeferencing,
radiometric calibration, anisotropy, spectral inversion).

Requires SBDART and the Zongo example dataset.
"""

# %%
# Data location
# -------------
# Camera and site files come from the Zongo example dataset, found by
# ``pam.datasets.zongo()``: set the ``PAM_ZONGO_DATA`` environment variable to its folder.
# The processing configuration names the DEM, the camera installations and the atmosphere;
# anisotropy coefficients, LUT grid and BioSNICAR emulator are the generic data of ``pam``.
import pam.datasets

SITE_DIR = pam.datasets.zongo() / "sites" / "zongo"

PROCESSING_FILE = SITE_DIR / "processing.yaml"
PHOTOS = {"vis": SITE_DIR / "photos" / "vis" / "IMG_1923.CR2",
          "nir": SITE_DIR / "photos" / "nir" / "IMG_2998.CR2"}
OUTLINE_FILE = SITE_DIR / "tongue_outline.gpkg"

# %%
# Site context
# ------------
# Everything that does not depend on the acquisition time is computed once per site:
# terrain attributes, camera viewsheds and viewing angles, spectral responses, forward model.
from pam.config.settings import ProcessingConfig
from pam.pipeline.context import prepare_site_context

context = prepare_site_context(ProcessingConfig.from_yaml(PROCESSING_FILE))

# %%
# Processing the pair
# -------------------
# The capture time is read from the EXIF metadata of the VIS photograph and converted to
# UTC with the clock offset of the camera. The photographs are projected on the DEM, then
# converted to albedo and inverted.
from pam.io.exif import read_exif_datetime, to_utc
from pam.pipeline.albedo import process_stack
from pam.pipeline.georeference import georeference_photos

time_utc = to_utc(read_exif_datetime(PHOTOS["vis"]), context.cameras["vis"].config.utc_offset)
stack = georeference_photos(context, PHOTOS)
products = process_stack(context, stack, time_utc)

print(f"Acquisition: {time_utc:%Y-%m-%d %H:%M} UTC, solar zenith {products.sun.zenith:.1f}°")
print(f"Inverted pixels: {products.inversion.inverted.sum()}")

# %%
# Result file
# -----------
# The products are saved as one multi-band GeoTIFF on the DEM grid, here in the current
# folder. Each band has a description (``bba``, ``albedo_vis_blue``...): QGIS shows it in
# the band list, and programs must read bands by description (:func:`pam.io.results.load_products`),
# not by index. A time series gives one file per acquisition, named ``pam_<UTC time>.tif``.
from pam.io.results import load_products, save_products

OUTPUT_FILE = f"pam_{time_utc:%Y%m%dT%H%M%SZ}.tif"
save_products(products, context.dem, OUTPUT_FILE)

bands, tags = load_products(OUTPUT_FILE)
print(f"{OUTPUT_FILE}: {len(bands)} bands")
print(", ".join(bands))
print(f"Time {tags['TIME_UTC']}, inversion bands {tags['INVERSION_BANDS']}")

# %%
# Glacier tongue
# --------------
# The outline of the tongue is turned into a mask on the DEM grid (cells whose centre lies
# inside). Statistics below are computed on the tongue; the maps show it with a margin.
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm

from pam.core.raster import polygon_mask

dem = context.dem
outline = gpd.read_file(OUTLINE_FILE).to_crs(dem.crs)
tongue = polygon_mask(dem, outline)
inverted = products.inversion.inverted & tongue
print(f"Tongue: {tongue.sum()} DEM cells, {inverted.sum()} inverted "
      f"({inverted.sum() / tongue.sum():.0%})")

north = dem.ymin + dem.rows * dem.dl


def crop(mask, margin):
    """Row and column slices around a mask, with a margin in cells."""
    rows, cols = np.nonzero(mask)
    return (slice(max(rows.min() - margin, 0), rows.max() + margin + 1),
            slice(max(cols.min() - margin, 0), cols.max() + margin + 1))


def show_map(ax, values, region, title, label, **kwargs):
    """Draws a map cropped to a region, with the tongue outline and a colour bar."""
    row_slice, col_slice = region
    extent = [dem.xmin + col_slice.start * dem.dl, dem.xmin + col_slice.stop * dem.dl,
              north - row_slice.stop * dem.dl, north - row_slice.start * dem.dl]
    image = ax.imshow(values[row_slice, col_slice], extent=extent, interpolation="nearest",
                      **kwargs)
    outline.boundary.plot(ax=ax, color="black", linewidth=1)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(image, ax=ax, label=label, shrink=0.8)
    return image


visible_area = crop(np.isfinite(products.bba), margin=10)
tongue_area = crop(tongue, margin=5)

# %%
# Broadband albedo
# ----------------
# The spectrum fitted to each pixel is integrated over the clear-sky irradiance of that
# pixel (topographically corrected). First the whole area seen by both cameras, with the
# tongue outline, then the tongue. Many cells are empty: they are hidden from one of the
# cameras, or one of their six channels is invalid (outside the calibration range,
# saturated), or an albedo is outside ]0, 1]. Only pixels with all channels valid are
# inverted.
fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
show_map(axes[0], products.bba, visible_area, "Area seen by both cameras", "BBA",
         cmap=cm.batlow, vmin=0, vmax=0.6)
show_map(axes[1], products.bba, tongue_area, "Glacier tongue", "BBA",
         cmap=cm.batlow, vmin=0, vmax=0.4)
fig.suptitle(f"Broadband albedo, {time_utc:%Y-%m-%d %H:%M} UTC")
plt.show()

bba_tongue = products.bba[inverted]
print(f"BBA on the tongue: median {np.median(bba_tongue):.3f}, 5-95 % "
      f"{np.percentile(bba_tongue, 5):.3f}-{np.percentile(bba_tongue, 95):.3f}")

# %%
# Spectral albedo of the camera channels
# --------------------------------------
# Albedo of each channel after the anisotropy correction (Ren et al., 2021), shown on all
# the pixels where it is valid, including those that were not inverted.
fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
for ax, (name, values) in zip(axes.flat, products.spectral.items()):
    show_map(ax, values, tongue_area, f"{name} ({products.wavelengths[name]:.2f} µm)",
             "Albedo", cmap=cm.batlow, vmin=0, vmax=0.4)
plt.show()

print("Median channel albedo on the tongue: " + ", ".join(
    f"{name} {np.median(values[inverted]):.3f}" for name, values in products.spectral.items()))

# %%
# Quality of the spectral inversion
# ---------------------------------
# RMSE between the observed channel albedos and those of the matched BioSNICAR spectrum.
# High values flag pixels the ice model does not fit (snow, rock, shadows, calibration
# issues).
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
show_map(ax, products.inversion.rmse, tongue_area, "Inversion RMSE", "RMSE (albedo)",
         cmap=cm.lajolla, vmin=0, vmax=np.nanpercentile(products.inversion.rmse[tongue], 98))
plt.show()

print(f"Inversion RMSE on the tongue: median {np.median(products.inversion.rmse[inverted]):.4f}")

# %%
# The retrieved BioSNICAR parameters (bubble radius, density, black carbon, dust) are also
# saved, but several ice states fit the six channels almost equally well: they are fit
# parameters, not measurements (see the spectral inversion example).

# %%
# Fitted spectrum of one pixel
# ----------------------------
# A typical pixel of the tongue (red circle on the map): the one whose six channel albedos
# are closest to the median spectrum of the tongue. The spectrum of its retrieved
# parameters is recomputed with the forward model, and its channel albedos with the
# irradiance used to build the image LUT (flat terrain at the DEM centre).
from pam.inversion.bands import band_albedo, effective_wavelengths, resample_irradiance
from pam.visualization.inversion import plot_fitted_spectrum

channels = np.stack([products.spectral[name] for name in products.inversion.bands], axis=-1)
median_spectrum = np.median(channels[inverted], axis=0)
distance = np.where(inverted, np.linalg.norm(channels - median_spectrum, axis=-1), np.inf)
pixel_row, pixel_col = np.unravel_index(np.argmin(distance), inverted.shape)
pixel_x = dem.xmin + (pixel_col + 0.5) * dem.dl
pixel_y = north - (pixel_row + 0.5) * dem.dl

model = context.forward_model
pixel_params = {name: values[pixel_row, pixel_col]
                for name, values in products.inversion.params.items()}
fitted_spectrum = model.spectra(pixel_params)[0]

x_center, y_center = dem.get_center_coordinates()
elevation = float(dem.get_elevation_from_coordinates(x_center, y_center))
flat_wl, flat_dir, flat_dif = context.irradiance_model.spectrum(
    elevation, time_utc, context.lat_center, context.lon_center)
irradiance = resample_irradiance(flat_wl, flat_dir + flat_dif, model.wavelengths)

modelled = band_albedo(fitted_spectrum[None, :], model.wavelengths, context.rsr, irradiance)
band_positions = effective_wavelengths(model.wavelengths, context.rsr, irradiance)

fig, (map_ax, spectrum_ax) = plt.subplots(1, 2, figsize=(14, 5), layout="constrained",
                                           width_ratios=(1, 1.4))
show_map(map_ax, products.bba, tongue_area, "Position of the pixel", "BBA",
         cmap=cm.batlow, vmin=0, vmax=0.4)
map_ax.plot(pixel_x, pixel_y, marker="o", markersize=10, markerfacecolor="none",
            markeredgecolor="red", markeredgewidth=2)
plot_fitted_spectrum(
    model.wavelengths, fitted_spectrum, band_positions,
    observed={name: products.spectral[name][pixel_row, pixel_col] for name in products.inversion.bands},
    modelled={name: modelled[name][0] for name in products.inversion.bands},
    title=(f"BBA {products.bba[pixel_row, pixel_col]:.3f}, "
           f"RMSE {products.inversion.rmse[pixel_row, pixel_col]:.4f}"),
    ax=spectrum_ax,
)
fig.suptitle(f"Fitted spectrum of the pixel ({pixel_x:.0f} E, {pixel_y:.0f} N)")
plt.show()

grid = context.inversion.grid
for name in ("rds", "rho", "black_carbon", "dust"):
    low, high = grid[name][:2]
    print(f"{name:13s} {pixel_params[name]:8.1f}   (grid {low}-{high})")

# %%
# Judge the result by the agreement between observed and modelled channel albedos, and
# check whether the retrieved parameters reach the bounds of the LUT grid: a parameter at
# a bound means that no ice state of the grid explains the observed channels, either
# because the grid is too narrow for the site, or because the channel albedos are not
# consistent with each other (anisotropy correction, radiometric calibration).
for name in ("rds", "rho", "black_carbon", "dust"):
    values = products.inversion.params[name][inverted]
    low, high = grid[name][:2]
    print(f"{name:13s} at the lower bound {np.mean(values == low):4.0%}, "
          f"at the upper bound {np.mean(values == high):4.0%}")

# %%
# Viewing the result in QGIS
# --------------------------
# Open the GeoTIFF (*Layer > Add Layer > Add Raster Layer*), then in the layer properties
# (*Symbology*) choose *Singleband pseudocolor* and the band to show, e.g. ``Band 01: bba``,
# with a 0-0.6 range. Empty pixels are transparent (no-data value NaN). The *Identify
# Features* tool gives the 18 values of a pixel. The tongue outline of the dataset
# (``sites/zongo/tongue_outline.gpkg``) opens as a vector layer (*Add Vector Layer*); the DEM
# and an orthophoto in the same coordinate system (EPSG:32719 for Zongo) help to place the map.

# %%
