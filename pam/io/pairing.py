"""
VIS/NIR photo pairing for Photograph Albedo Mapping (PAM).

The two cameras are triggered independently, so each VIS photograph is matched
with the NIR photograph taken closest in time (compared in UTC, after applying
each camera's clock offset), within a tolerance.
"""

# Standard library imports
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

# Local application imports
from pam.io.exif import read_exif_datetime, to_utc

# Maximum capture time difference between a VIS and a NIR photograph of the same pair
DEFAULT_PAIRING_TOLERANCE = timedelta(minutes=5)


@dataclass(frozen=True)
class PhotoPair:
    """A VIS and a NIR photograph taken at (nearly) the same time."""
    vis_path: Path
    nir_path: Path
    vis_time_utc: datetime
    nir_time_utc: datetime

    @property
    def time_diff(self):
        """Absolute time difference between the two photographs."""
        return abs(self.vis_time_utc - self.nir_time_utc)


def scan_photos(folder, utc_offset_hours, extension=".cr2"):
    """
    Lists the photographs of a folder with their UTC capture times.

    Args:
        folder (str or Path): Folder containing the photographs.
        utc_offset_hours (float): Offset of the camera clock from UTC in hours.
        extension (str): File extension to keep (case-insensitive).

    Returns:
        list[tuple[Path, datetime]]: (path, UTC capture time) sorted by time. Files
                                     without a readable EXIF date are skipped.
    """
    photos = []
    for file_path in sorted(Path(folder).iterdir()):
        if file_path.suffix.lower() != extension.lower():
            continue

        camera_time = read_exif_datetime(file_path)
        if camera_time is None:
            print(f"Warning: no EXIF date for {file_path.name}, skipped.")
            continue

        photos.append((file_path.resolve(), to_utc(camera_time, utc_offset_hours)))

    return sorted(photos, key=lambda photo: photo[1])


def filter_by_time_of_day(photos, start, end):
    """
    Keeps the photographs taken within a daily time window.

    Args:
        photos (list[tuple[Path, datetime]]): (path, capture time) records.
        start (datetime.time): Start of the window, in the same timezone as the
                               capture times (UTC for `scan_photos` outputs).
        end (datetime.time): End of the window (inclusive).

    Returns:
        list[tuple[Path, datetime]]: The records whose time of day is within the window.
    """
    return [(path, dt) for path, dt in photos if start <= dt.time() <= end]


def pair_photos(vis_photos, nir_photos, tolerance=DEFAULT_PAIRING_TOLERANCE):
    """
    Matches VIS and NIR photographs one-to-one by closest capture time.

    Candidate pairs within the tolerance are accepted from the smallest time
    difference upwards, so a photograph is never used in two pairs.

    Args:
        vis_photos (list[tuple[Path, datetime]]): VIS (path, UTC capture time) records.
        nir_photos (list[tuple[Path, datetime]]): NIR (path, UTC capture time) records.
        tolerance (timedelta): Maximum time difference allowed within a pair.

    Returns:
        list[PhotoPair]: Pairs sorted by VIS capture time.
    """
    candidates = []
    for i, (_, vis_time) in enumerate(vis_photos):
        for j, (_, nir_time) in enumerate(nir_photos):
            diff = abs(vis_time - nir_time)
            if diff <= tolerance:
                candidates.append((diff, i, j))

    used_vis, used_nir = set(), set()
    pairs = []
    for _, i, j in sorted(candidates):
        if i in used_vis or j in used_nir:
            continue
        used_vis.add(i)
        used_nir.add(j)
        (vis_path, vis_time), (nir_path, nir_time) = vis_photos[i], nir_photos[j]
        pairs.append(PhotoPair(Path(vis_path), Path(nir_path), vis_time, nir_time))

    return sorted(pairs, key=lambda pair: pair.vis_time_utc)


def save_pairs(pairs, filename):
    """
    Saves photo pairs to a JSON file (times in ISO 8601 UTC).

    Args:
        pairs (list[PhotoPair]): Pairs to save.
        filename (str or Path): Output JSON file.
    """
    records = [
        {
            "vis_path": str(pair.vis_path),
            "nir_path": str(pair.nir_path),
            "vis_time_utc": pair.vis_time_utc.isoformat(),
            "nir_time_utc": pair.nir_time_utc.isoformat(),
            "time_diff_seconds": pair.time_diff.total_seconds(),
        }
        for pair in pairs
    ]
    with open(filename, 'w') as f:
        json.dump(records, f, indent=4)


def load_pairs(filename):
    """
    Loads photo pairs saved with `save_pairs`.

    Args:
        filename (str or Path): JSON file written by `save_pairs`.

    Returns:
        list[PhotoPair]: The saved pairs.
    """
    with open(filename, 'r') as f:
        records = json.load(f)

    return [
        PhotoPair(
            vis_path=Path(record["vis_path"]),
            nir_path=Path(record["nir_path"]),
            vis_time_utc=datetime.fromisoformat(record["vis_time_utc"]),
            nir_time_utc=datetime.fromisoformat(record["nir_time_utc"]),
        )
        for record in records
    ]
