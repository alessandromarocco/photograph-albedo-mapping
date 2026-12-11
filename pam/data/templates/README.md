# Configuration templates

Copy these files, then replace every `<...>` value: the loaders refuse a file that still holds
one. Paths in a file are relative to that file.

| File | One per | Holds |
|---|---|---|
| `instrument.yaml` | camera body | model, serial number, sensor size, bands, spectral response (RSR) |
| `calibration.yaml` | body and exposure setting | radiometric calibration `L = gain·DN − offset` (written by the Spectralon calibration tool) |
| `installation.yaml` | camera, site and period without change | instrument and calibration used, pose, focal length, clock, protective glass |
| `atmosphere.yml` | site | SBDART clear-sky atmosphere |
| `processing.yaml` | processing run | DEM, installations, atmosphere, options |

Suggested layout of a dataset:

```
instruments/<serial>/instrument.yaml
instruments/<serial>/RSR.csv
instruments/<serial>/calibrations/<setting>.yaml     e.g. ISO200_1-640s_f8_24mm.yaml
sites/<site>/installations/<camera>_<period>.yaml
sites/<site>/atmosphere.yml
sites/<site>/dem.tif
```

The RSR must be measured on the camera body: `pam` ships none (CSV format in `instrument.yaml`).
