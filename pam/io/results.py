"""
Albedo result files for Photograph Albedo Mapping (PAM).

The products of one acquisition are saved as one multi-band GeoTIFF on the DEM grid
(float32, deflate, nodata NaN), named ``pam_<YYYYmmddTHHMMSSZ>.tif`` after the UTC
acquisition time. Each band has a description (its product name); always read bands by
description (`load_products`), never by index: the number of bands depends on the
configuration (cameras, retrieved parameters).

Band order, for the Zongo configuration (two cameras, ice LUT):

====  ========================  =====================================================
Band  Description               Content
====  ========================  =====================================================
1     ``bba``                   Broadband albedo (Eq. 2.4)
2-5   ``rds``, ``rho``,         Retrieved BioSNICAR parameters (LUT grid order; the
      ``black_carbon``,         constant solar zenith is not saved). Fit parameters,
      ``dust``                  not measurements.
6     ``inversion_rmse``        RMSE between observed and matched LUT channel albedos
7-12  ``albedo_<band>``         Spectral albedo after anisotropy correction (Eq. 4.9)
13-18 ``lambertian_<band>``     Lambertian albedo pi*L/E (Eq. 4.8)
====  ========================  =====================================================

Channel bands are sorted by increasing wavelength (vis_blue, vis_green, vis_red, nir_blue,
nir_green, nir_red) and carry a ``WAVELENGTH`` band tag (channel peak, µm). Spectral
albedos are not clipped to [0, 1]; pixels without a valid inversion are NaN in the BBA,
parameter and RMSE bands.

File tags: ``TIME_UTC`` (ISO 8601), ``SUN_ZENITH`` and ``SUN_AZIMUTH`` (degrees, apparent
zenith at the DEM centre), ``INVERSION_BANDS`` (channels used by the inversion, comma
separated) and ``LUT_METADATA`` (JSON provenance of the image LUT).

The legacy files (``pam_results_*.tif``) had another layout: rds, rho, black_carbon, dust,
BBA, then the six spectral albedos.
"""

# Standard library imports
import json

# Third-party library imports
import numpy as np
import rasterio
from rasterio.transform import from_origin


def products_to_bands(products):
    """
    Lists the maps of AlbedoProducts in file order.

    Returns:
        dict: Band description -> 2D map. Broadband albedo, retrieved parameters, inversion
              RMSE, then spectral and Lambertian albedo per channel by increasing wavelength.
    """
    channels = sorted(products.spectral, key=products.wavelengths.get)

    bands = {"bba": products.bba}
    bands.update({name: values for name, values in products.inversion.params.items()
                  if name != "solzen"})
    bands["inversion_rmse"] = products.inversion.rmse
    bands.update({f"albedo_{name}": products.spectral[name] for name in channels})
    bands.update({f"lambertian_{name}": products.lambertian[name] for name in channels})
    return bands


def band_wavelength(description, wavelengths):
    """Peak wavelength (µm) of a channel band description, None for other bands."""
    for prefix in ("albedo_", "lambertian_"):
        if description.startswith(prefix):
            return wavelengths.get(description[len(prefix):])
    return None


def save_products(products, raster, filename):
    """
    Saves albedo products as a multi-band GeoTIFF (layout in the module docstring).

    Args:
        products (AlbedoProducts): Products of one acquisition.
        raster (Raster): Raster giving the grid (the DEM).
        filename (str or Path): Output GeoTIFF.
    """
    bands = products_to_bands(products)
    north = raster.ymin + raster.rows * raster.dl

    with rasterio.open(
        filename, 'w', driver='GTiff', height=raster.rows, width=raster.cols,
        count=len(bands), dtype='float32', crs=raster.crs,
        transform=from_origin(raster.xmin, north, raster.dl, raster.dl),
        nodata=np.nan, compress='deflate',
    ) as dst:
        for i, (name, values) in enumerate(bands.items(), start=1):
            dst.write(np.asarray(values, dtype=np.float32), i)
            dst.set_band_description(i, name)
            wavelength = band_wavelength(name, products.wavelengths)
            if wavelength is not None:
                dst.update_tags(i, WAVELENGTH=f"{wavelength}")
        dst.update_tags(
            TIME_UTC=products.time_utc.isoformat(),
            SUN_ZENITH=f"{products.sun.zenith:.4f}",
            SUN_AZIMUTH=f"{products.sun.azimuth:.4f}",
            INVERSION_BANDS=",".join(products.inversion.bands),
            LUT_METADATA=json.dumps(products.lut_metadata),
        )


def load_products(filename):
    """
    Loads an albedo result GeoTIFF written by `save_products`.

    Returns:
        tuple: (bands, tags): band description -> 2D map, and the file tags.
    """
    with rasterio.open(filename) as src:
        bands = {name: src.read(i) for i, name in enumerate(src.descriptions, start=1)}
        tags = src.tags()
    return bands, tags
