"""
EXIF timestamp utilities for Photograph Albedo Mapping (PAM).

Camera clocks are set to an arbitrary local time (e.g. the 2023 Zongo cameras were
set to UTC+2), so EXIF timestamps are converted to UTC with a per-camera offset
before any solar or atmospheric computation.
"""

# Standard library imports
from datetime import datetime, timedelta, timezone

# Third-party library imports
import exifread

EXIF_DATETIME_FORMAT = "%Y:%m:%d %H:%M:%S"


def parse_exif_datetime(date_str):
    """
    Parses an EXIF date string ('YYYY:MM:DD HH:MM:SS') into a naive datetime.

    Args:
        date_str (str): EXIF formatted date and time.

    Returns:
        datetime: Naive datetime in the camera clock time.
    """
    return datetime.strptime(date_str.strip(), EXIF_DATETIME_FORMAT)


def read_exif_datetime(file_path):
    """
    Reads the capture time of an image from its EXIF metadata.

    Uses 'EXIF DateTimeOriginal' and falls back on 'Image DateTime'.

    Args:
        file_path (str or Path): Path to the image file (e.g. a .CR2 RAW file).

    Returns:
        datetime or None: Naive datetime in the camera clock time, or None if the
                          file has no readable date tag.
    """
    with open(file_path, 'rb') as f:
        # details=False skips the MakerNote data, which is much faster
        tags = exifread.process_file(f, details=False)

    date_tag = tags.get('EXIF DateTimeOriginal') or tags.get('Image DateTime')
    if date_tag is None:
        return None

    try:
        return parse_exif_datetime(str(date_tag))
    except ValueError:
        return None


def to_utc(camera_time, utc_offset_hours):
    """
    Converts a camera clock time into an aware UTC datetime.

    Args:
        camera_time (datetime): Naive datetime read from the camera clock.
        utc_offset_hours (float): Offset of the camera clock from UTC in hours
                                  (e.g. +2.0 for a clock set to CEST, -4.0 for Bolivia).

    Returns:
        datetime: Timezone-aware datetime in UTC.
    """
    if camera_time.tzinfo is not None:
        raise ValueError("camera_time must be naive (camera clock time without timezone).")

    camera_tz = timezone(timedelta(hours=utc_offset_hours))
    return camera_time.replace(tzinfo=camera_tz).astimezone(timezone.utc)
