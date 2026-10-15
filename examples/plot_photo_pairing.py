"""
Pairing VIS and NIR photographs
===============================

The VIS and NIR cameras are triggered independently and their clocks are not set to UTC.
Before any processing, each VIS photograph is matched with the NIR photograph taken
closest in time. This example shows the pairing functions of :mod:`pam.io` on synthetic
capture times, so it runs without any data.
"""

# %%
# From camera clock time to UTC
# -----------------------------
# EXIF timestamps are camera clock times. Each camera configuration gives the offset of
# its clock from UTC (``utc_offset``); the 2023 Zongo cameras were set to CEST (UTC+2).
from datetime import datetime, time, timedelta
from pathlib import Path

from pam.io.exif import parse_exif_datetime, to_utc

camera_time = parse_exif_datetime("2023:10:14 15:59:11")
print("Camera clock:", camera_time)
print("UTC:         ", to_utc(camera_time, utc_offset_hours=2.0))

# %%
# Synthetic photo series
# ----------------------
# With real data, :func:`pam.io.pairing.scan_photos` lists a folder of RAW files and
# returns ``(path, UTC capture time)`` records. Here we build such records by hand: one
# photograph every 3 hours for each camera, with a small clock drift between cameras and
# one NIR photograph missing.
def synthetic_series(prefix, start, n_photos, drift=timedelta(0), skip=()):
    return [
        (Path(f"{prefix}_{i:04d}.CR2"), to_utc(start + i * timedelta(hours=3) + drift, 2.0))
        for i in range(n_photos)
        if i not in skip
    ]

start = datetime(2023, 10, 14, 7, 0)
vis_photos = synthetic_series("VIS", start, n_photos=8)
nir_photos = synthetic_series("NIR", start, n_photos=8, drift=timedelta(seconds=46), skip={3})

print(f"{len(vis_photos)} VIS and {len(nir_photos)} NIR photographs")

# %%
# Keeping a daily time window
# ---------------------------
# Only photographs taken around solar noon are useful for albedo retrieval. The window is
# expressed in UTC, like the capture times (Bolivia is UTC-4, so 08:00-17:00 local time
# is 12:00-21:00 UTC).
from pam.io.pairing import filter_by_time_of_day

vis_photos = filter_by_time_of_day(vis_photos, time(12, 0), time(21, 0))
nir_photos = filter_by_time_of_day(nir_photos, time(12, 0), time(21, 0))

for path, dt in vis_photos:
    print(path.name, dt.isoformat())

# %%
# Matching the two cameras
# ------------------------
# Each VIS photograph gets the closest NIR photograph within the tolerance, and a
# photograph is never used in two pairs. The VIS photograph without NIR counterpart stays
# unpaired.
from pam.io.pairing import pair_photos

pairs = pair_photos(vis_photos, nir_photos, tolerance=timedelta(minutes=5))

for pair in pairs:
    print(f"{pair.vis_path.name} <-> {pair.nir_path.name}  (Δt = {pair.time_diff})")

# %%
# Saving the pairs
# ----------------
# The pairs are saved to a JSON file (times in ISO 8601 UTC) and reloaded by the
# processing steps with :func:`pam.io.pairing.load_pairs`.
import tempfile

from pam.io.pairing import load_pairs, save_pairs

with tempfile.TemporaryDirectory() as tmp_dir:
    pairs_file = Path(tmp_dir) / "pairs.json"
    save_pairs(pairs, pairs_file)
    print(pairs_file.read_text()[:300], "...")
    assert load_pairs(pairs_file) == pairs
