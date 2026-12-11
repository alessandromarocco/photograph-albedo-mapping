# Generic BioSNICAR emulators

Emulators of the BioSNICAR radiative transfer model, used by the examples to build the look-up
tables of the spectral inversion. They cover wide parameter ranges and no site in particular:
**to process your own data, build an emulator suited to your site** with the `pam_emulator`
project (`pam-emulator build CONFIG.yaml`).

| | `glacier_ice_generic.npz` | `snow_generic.npz` |
|---|---|---|
| Surface | Bubbly ice, Fresnel interface | Granular snow, spherical grains |
| `rds` (µm) | Bubble radius, 100–5000 | Grain radius, 30–1500 |
| `rho` (kg m⁻³) | 650–910 | 400 (fixed) |
| `black_carbon` (ppb) | 0–5000 | 0–2000 |
| `dust` (ppb) | 0–100 000 | 0–1 000 000 |
| `solzen` (°) | 1–85 | 1–85 |
| Channel albedo error, mean absolute | 0.0008–0.0009 | 0.0002–0.0003 |
| Channel albedo error, 99th percentile | 0.003–0.004 | 0.001–0.0015 |

Both: clear sky (direct beam only), no algae, dry, impurities in the top 2 cm of a column thick
enough to be semi-infinite (2 cm + 100 m). The errors compare the emulator with BioSNICAR on
10 000 spectra kept out of the training, not with measurements.

Built on 2026-12-11 from 100 000 BioSNICAR spectra each (biosnicar-py commit `fe74eeef`). The
full configuration is stored in the metadata of each file.

BioSNICAR is distributed under the MIT License, Copyright (c) 2025 Joseph Cook
(<https://github.com/jmcook1186/biosnicar-py>). Its authors ask to cite Cook et al. (2020,
doi:10.5194/tc-14-309-2020) and Flanner et al. (2007, doi:10.1029/2006JD008003) and, for the
adding-doubling solver used here, Dang et al. (2019) and Whicker et al. (2022).
