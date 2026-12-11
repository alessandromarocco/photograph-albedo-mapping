"""
EXIF utilities for Photograph Albedo Mapping (PAM): capture time, camera body and exposure.

Camera clocks are set to an arbitrary local time (e.g. the 2023 Zongo cameras were
set to UTC+2), so EXIF timestamps are converted to UTC with a per-camera offset
before any solar or atmospheric computation.
"""

# Standard library imports
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction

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


# Tags of the body serial number: standard EXIF 2.3 tag, then the Canon MakerNote (EOS 5D Mark
# II, 400D: only the MakerNote has it)
SERIAL_TAGS = ('EXIF BodySerialNumber', 'MakerNote SerialNumber')


def read_camera_id(file_path):
    """
    Reads the camera model and body serial number of an image.

    The serial number tells two bodies of the same model apart: each body has its own
    radiometric calibration.

    Args:
        file_path (str or Path): Path to the image file (e.g. a .CR2 RAW file).

    Returns:
        dict: 'make', 'model' and 'serial' (str, None when the tag is missing).
    """
    with open(file_path, 'rb') as f:
        # details=True: the Canon serial number is in the MakerNote
        tags = exifread.process_file(f, details=True)

    def text(*keys):
        values = [str(tags[key]).strip() for key in keys if key in tags]
        return next((value for value in values if value), None)

    return {'make': text('Image Make'), 'model': text('Image Model'),
            'serial': text(*SERIAL_TAGS)}


@dataclass(frozen=True, order=True)
class ExposureSetting:
    """
    Exposure setting of a photograph. A radiometric calibration holds for one setting.

    Attributes:
        iso (int): ISO speed.
        exposure_time (Fraction): Exposure time (s).
        aperture (float): f-number.
        focal_length (float): Focal length (mm).
    """
    iso: int
    exposure_time: Fraction
    aperture: float
    focal_length: float

    @property
    def text(self):
        """'ISO 800, 1/3200 s, f/8, 28 mm', as in the calibration files."""
        return (f"ISO {self.iso}, {self.exposure_time} s, f/{self.aperture:g}, "
                f"{self.focal_length:g} mm")

    @property
    def label(self):
        """Name usable in file names: 'ISO800_1-3200s_f8_28mm'."""
        time = str(self.exposure_time).replace('/', '-')
        return f"ISO{self.iso}_{time}s_f{self.aperture:g}_{self.focal_length:g}mm"


def read_exposure_setting(file_path):
    """
    Reads the exposure setting of an image from its EXIF metadata.

    Args:
        file_path (str or Path): Path to the image file (e.g. a .CR2 RAW file).

    Returns:
        ExposureSetting: Setting of the photograph.

    Raises:
        ValueError: If one of the four EXIF tags is missing.
    """
    with open(file_path, 'rb') as f:
        tags = exifread.process_file(f, details=False)

    def value(key):
        tag = tags.get(f'EXIF {key}')
        if tag is None:
            raise ValueError(f"{file_path}: no EXIF {key}.")
        return tag.values[0]

    def fraction(ratio):
        return Fraction(ratio.num, ratio.den) if hasattr(ratio, 'num') else Fraction(ratio)

    return ExposureSetting(
        iso=int(value('ISOSpeedRatings')),
        exposure_time=fraction(value('ExposureTime')),
        aperture=float(fraction(value('FNumber'))),
        focal_length=float(fraction(value('FocalLength'))),
    )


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
