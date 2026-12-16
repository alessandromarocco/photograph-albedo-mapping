# PAM – Photograph Albedo Mapping

PAM retrieves maps of the **spectral and broadband albedo** of glacier surfaces from oblique photographs taken by fixed terrestrial cameras: one visible (VIS) camera and one camera modified for the near infrared (NIR), three channels each. It re-implements and extends the methods of Corripio (2004), Dumont (2010) and Goutard (2025), as described in Marocco (2026).

> **Status: research code under development.** The method works on the Zongo glacier (Bolivia) example, but the radiometric calibrations are preliminary and the results have only been compared with one weather station. Interfaces may still change.

## What it does

For a pair of simultaneous VIS and NIR photographs and a digital elevation model (DEM):

1. **Georeferencing**: projects the DEM into each photograph (monoplotting) with the camera pose fitted on ground control points, masks the cells the camera cannot see, and maps the photographs back onto the DEM grid.
2. **Incident irradiance**: clear-sky direct and diffuse spectra from SBDART, corrected for the slope, aspect and sky-view factor of each cell, integrated over the spectral response of each camera channel.
3. **Radiometry**: converts the linear RAW sensor values into radiance with a calibration fitted on Spectralon panels, then into Lambertian albedo, corrected for the anisotropic reflectance of ice (Ren et al., 2021).
4. **Spectral inversion**: finds the BioSNICAR surface (bubble or grain radius, density, black carbon, dust) whose channel albedos match the six measured ones, and integrates its spectrum over the local irradiance to obtain the broadband albedo.

Results are written as one GeoTIFF per acquisition, with named bands (broadband albedo, retrieved parameters, spectral and Lambertian albedo of each channel), readable in any GIS such as QGIS.

## Installation

PAM needs Python 3.10 to 3.13 and runs on **Linux** (x86_64): the SBDART radiative transfer model comes with the `atmosrt` package, which is compiled for Linux only. On Windows, use WSL (Windows Subsystem for Linux). GDAL is best installed with conda. The BioSNICAR emulators used by the spectral inversion are read by PAM itself: BioSNICAR is not needed.

```bash
git clone https://github.com/alessandromarocco/photograph-albedo-mapping.git
cd photograph-albedo-mapping
conda create -n pam -c conda-forge python=3.12 gdal rasterio pyproj geopandas rawpy
conda activate pam
pip install atmosrt    # SBDART radiative transfer model
pip install -e .       # PAM
```

To run the tests: `pip install -e ".[dev]"`, then `pytest`.

## Example data

The examples use the **Zongo example dataset**: two camera bodies (spectral responses and calibrations), their installation on the Zongo glacier, a DEM, an SBDART atmosphere, two example photographs and an outline of the glacier tongue. It is not part of the repository (it will be published on Zenodo; for now it is shared on request). Once you have the folder, tell PAM where it is:

```bash
conda env config vars set PAM_ZONGO_DATA=/path/to/pam-zongo-example
conda activate pam    # reactivate to apply
```

## Quick start

Process the example pair of photographs:

```python
import pam.datasets
from pam.config.settings import ProcessingConfig
from pam.io.exif import read_exif_datetime, to_utc
from pam.io.results import save_products
from pam.pipeline.albedo import process_stack
from pam.pipeline.context import prepare_site_context
from pam.pipeline.georeference import georeference_photos

site = pam.datasets.zongo() / "sites" / "zongo"
context = prepare_site_context(ProcessingConfig.from_yaml(site / "processing.yaml"))

photos = {"vis": site / "photos" / "vis" / "IMG_1923.CR2",
          "nir": site / "photos" / "nir" / "IMG_2998.CR2"}
utc_offset = context.cameras["vis"].config.utc_offset
time_utc = to_utc(read_exif_datetime(photos["vis"]), utc_offset)

stack = georeference_photos(context, photos)          # photographs projected on the DEM
products = process_stack(context, stack, time_utc)    # spectral albedo, inversion, BBA
save_products(products, context.dem, "pam_example.tif")
```

A time series is processed the same way: `pam.io.pairing` pairs the VIS and NIR photographs by capture time, and `pam.pipeline.batch.run_batch` processes every pair.

The [`examples/`](examples/) folder shows each step with figures (pairing of the photographs, terrain attributes, georeferencing, radiometric calibration, anisotropy, spectral inversion of ice and snow) and the albedo maps of the example pair (`plot_albedo_maps.py`). Each file runs as a script or cell by cell (`# %%`).

## Your own cameras and site

PAM describes a camera with three files, so that each piece of information is written once:

| File | One per | Holds |
|---|---|---|
| instrument | camera body | model, serial number, sensor size, bands, spectral response (RSR) |
| calibration | body and exposure setting | radiometric calibration `L = gain·DN − offset` |
| installation | camera on a site, for a period without change | instrument and calibration used, pose, focal length, clock offset, protective glass |

A processing configuration then names the DEM, the installations and the SBDART atmosphere of the site. Commented templates, with the suggested folder layout, are in [`pam/data/templates/`](pam/data/templates/): the loaders refuse any `<...>` value left in them. A calibration holds for one camera body at one exposure setting: PAM refuses a photograph whose EXIF serial number or setting differs.

The spectral response must be measured on your camera body: PAM ships none. The generic BioSNICAR emulators of [`pam/data/inversion/emulators/`](pam/data/inversion/emulators/) cover wide ranges; for your own data, an emulator built for your site is advised.

## Limitations

- Clear sky only (SBDART without clouds); no light reflected by the surrounding slopes.
- The anisotropy correction and the default inversion assume bare ice for the whole image; snow can be inverted, but there is no snow/ice classification yet.
- The calibrations of the Zongo cameras are preliminary (no vignetting correction, uncertain pyranometer range for the reference irradiance).
- The camera pose must match the photographs: a camera that moves needs a new pose.
- Each DEM cell takes the value of a single photograph pixel, not the mean of the pixels it covers: the albedo of a cell is noisy (averaging is planned).

## Repository layout

```
pam/            the library: config, core (rasters, photographs, cameras), geometry,
                radiometry, inversion, io, pipeline, visualization
pam/data/       generic data: anisotropy coefficients, LUT grids, BioSNICAR emulators, templates
examples/       documented examples
tests/          unit tests (synthetic data only)
```

## How to cite

PAM has no publication or DOI yet. Until then, please cite the software and the report that describes the method:

> Marocco, A. (2026). *PAM – Photograph Albedo Mapping* (version 0.2.0) [Computer software]. https://github.com/alessandromarocco/photograph-albedo-mapping

> Marocco, A. (2026). *A terrestrial camera-based method for monitoring spatio-temporal glacier albedo evolution: improvements and application to Zongo glacier (Bolivia)* [Master's internship report]. Institut des Géosciences de l'Environnement, Grenoble; École normale supérieure – PSL.

Please also cite the methods and models PAM builds on (below), in particular SBDART (Ricchiazzi et al., 1998) and BioSNICAR (Cook et al., 2020; Flanner et al., 2007; for the adding-doubling solver of the generic emulators, Dang et al., 2019; Whicker et al., 2022).

## References

- Cook, J. M., Tedstone, A. J., Williamson, C., et al. (2020). Glacier algae accelerate melt rates on the south-western Greenland Ice Sheet. *The Cryosphere*, 14, 309–330. https://doi.org/10.5194/tc-14-309-2020
- Corripio, J. G. (2004). Snow surface albedo estimation using terrestrial photography. *International Journal of Remote Sensing*, 25, 5705–5729. https://doi.org/10.1080/01431160410001709002
- Dang, C., Zender, C. S., & Flanner, M. G. (2019). Intercomparison and improvement of two-stream shortwave radiative transfer schemes in Earth system models for a unified treatment of cryospheric surfaces. *The Cryosphere*, 13, 2325–2343. https://doi.org/10.5194/tc-13-2325-2019
- Dumont, M. (2010). *Détermination de l'albédo des surfaces enneigées par télédétection : application à la reconstruction du bilan de masse du glacier de Saint Sorlin* [PhD thesis]. Université Paris-Est. https://pastel.hal.science/tel-00582925
- Flanner, M. G., Zender, C. S., Randerson, J. T., & Rasch, P. J. (2007). Present-day climate forcing and response from black carbon in snow. *Journal of Geophysical Research: Atmospheres*, 112, D11202. https://doi.org/10.1029/2006JD008003
- Goutard, A. (2025). *Ice surfaces of mountain glaciers: importance of liquid water and albedo variability* [PhD thesis]. Université Grenoble Alpes. https://theses.hal.science/tel-05568323
- Marocco, A. (2026). *A terrestrial camera-based method for monitoring spatio-temporal glacier albedo evolution: improvements and application to Zongo glacier (Bolivia)* [Master's internship report]. Institut des Géosciences de l'Environnement, Grenoble; École normale supérieure – PSL.
- Ren, S., Miles, E. S., Jia, L., Menenti, M., Kneib, M., Buri, P., McCarthy, M. J., Shaw, T. E., Yang, W., & Pellicciotti, F. (2021). Anisotropy parameterization development and evaluation for glacier surface albedo retrieval from satellite observations. *Remote Sensing*, 13, 1714. https://doi.org/10.3390/rs13091714
- Ricchiazzi, P., Yang, S., Gautier, C., & Sowle, D. (1998). SBDART: a research and teaching software tool for plane-parallel radiative transfer in the Earth's atmosphere. *Bulletin of the American Meteorological Society*, 79, 2101–2114. https://doi.org/10.1175/1520-0477(1998)079%3C2101:SARATS%3E2.0.CO;2
- Whicker, C. A., et al. (2022). SNICAR-ADv4: a physically based radiative transfer model to represent the spectral albedo of glacier ice. *The Cryosphere*, 16, 1197–1220. https://doi.org/10.5194/tc-16-1197-2022

## Authors and acknowledgements

Alessandro Marocco, Institut des Géosciences de l'Environnement (IGE), Grenoble.

Supervised by Fanny Brun and Marion Réveillet (IGE), in the Climate, Cryosphere, Hydrosphere (C2H) team of the IGE: first during a Master's internship (École normale supérieure – PSL, 2026), then during a PhD.

PAM was developed with the help of an AI coding assistant (Claude, Anthropic). The author reviewed the code and is responsible for it.

## Licence

PAM is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version (GPL-3.0-or-later). See [`LICENSE`](LICENSE).

PAM is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.

The generic emulators in `pam/data/inversion/emulators/` are derived from BioSNICAR (MIT License, Copyright (c) 2025 Joseph Cook): see their README.
