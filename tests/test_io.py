"""
Unit tests for pam.io (EXIF timestamps, UTC conversion and VIS/NIR pairing).

EXIF reading is mocked; the pairing logic is tested on synthetic capture times.
"""

import pytest
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from unittest.mock import patch, MagicMock

# Local application imports
from pam.io.exif import parse_exif_datetime, read_camera_id, read_exif_datetime, to_utc
from pam.io.pairing import (
    PhotoPair, scan_photos, filter_by_time_of_day, pair_photos, save_pairs, load_pairs
)


def utc(*args):
    """Shortcut for an aware UTC datetime."""
    return datetime(*args, tzinfo=timezone.utc)


# ==============================================================================
# TESTS: EXIF & UTC CONVERSION
# ==============================================================================

def test_parse_exif_datetime():
    """EXIF strings use colons in the date part."""
    assert parse_exif_datetime("2023:10:14 15:59:11") == datetime(2023, 10, 14, 15, 59, 11)


@patch('pam.io.exif.exifread.process_file')
def test_read_exif_datetime_fallback_and_missing(mock_exif, tmp_path):
    """Falls back on 'Image DateTime' and returns None when no date tag exists."""
    raw_file = tmp_path / "IMG_0001.CR2"
    raw_file.write_bytes(b"")

    mock_exif.return_value = {'Image DateTime': "2023:10:14 15:59:11"}
    assert read_exif_datetime(raw_file) == datetime(2023, 10, 14, 15, 59, 11)

    mock_exif.return_value = {}
    assert read_exif_datetime(raw_file) is None


@patch('pam.io.exif.exifread.process_file')
def test_read_camera_id_standard_tag_then_makernote(mock_exif, tmp_path):
    raw_file = tmp_path / "IMG_0001.CR2"
    raw_file.write_bytes(b"")
    mock_exif.return_value = {'Image Make': 'Canon', 'Image Model': 'Canon EOS 5D Mark II',
                              'MakerNote SerialNumber': '3331611977'}
    assert read_camera_id(raw_file) == {'make': 'Canon', 'model': 'Canon EOS 5D Mark II',
                                        'serial': '3331611977'}
    mock_exif.return_value = {'EXIF BodySerialNumber': '042', 'MakerNote SerialNumber': '7'}
    assert read_camera_id(raw_file)['serial'] == '042'
    mock_exif.return_value = {}
    assert read_camera_id(raw_file) == {'make': None, 'model': None, 'serial': None}


def test_to_utc_positive_and_negative_offsets():
    """A CEST clock (UTC+2) is 2 h ahead of UTC; a Bolivian clock (UTC-4) is 4 h behind."""
    camera_time = datetime(2023, 10, 14, 15, 59, 11)

    assert to_utc(camera_time, 2.0) == utc(2023, 10, 14, 13, 59, 11)
    assert to_utc(camera_time, -4.0) == utc(2023, 10, 14, 19, 59, 11)


def test_to_utc_crosses_midnight():
    """The date changes when the offset crosses midnight."""
    assert to_utc(datetime(2023, 10, 15, 1, 0), 2.0) == utc(2023, 10, 14, 23, 0)


def test_to_utc_rejects_aware_datetime():
    """Camera clock times must be naive, to avoid applying an offset twice."""
    with pytest.raises(ValueError):
        to_utc(utc(2023, 10, 14, 12, 0), 2.0)


# ==============================================================================
# TESTS: SCANNING & FILTERING
# ==============================================================================

@patch('pam.io.pairing.read_exif_datetime')
def test_scan_photos_converts_to_utc_and_skips_undated(mock_read, tmp_path):
    """Keeps only RAW files with a date, converted to UTC and sorted by time."""
    for name in ("IMG_2.CR2", "IMG_1.cr2", "IMG_3.CR2", "notes.txt"):
        (tmp_path / name).write_bytes(b"")

    dates = {
        "IMG_1.cr2": datetime(2023, 10, 14, 18, 0),
        "IMG_2.CR2": datetime(2023, 10, 14, 15, 0),
        "IMG_3.CR2": None,
    }
    mock_read.side_effect = lambda path: dates[Path(path).name]

    photos = scan_photos(tmp_path, utc_offset_hours=2.0)

    assert [path.name for path, _ in photos] == ["IMG_2.CR2", "IMG_1.cr2"]
    assert [dt for _, dt in photos] == [utc(2023, 10, 14, 13, 0), utc(2023, 10, 14, 16, 0)]


def test_filter_by_time_of_day():
    """The daily window is inclusive and ignores the date."""
    photos = [
        (Path("a"), utc(2023, 10, 14, 11, 29)),
        (Path("b"), utc(2023, 10, 14, 11, 30)),
        (Path("c"), utc(2023, 10, 15, 19, 30)),
        (Path("d"), utc(2023, 10, 15, 19, 31)),
    ]
    kept = filter_by_time_of_day(photos, time(11, 30), time(19, 30))
    assert [path.name for path, _ in kept] == ["b", "c"]


# ==============================================================================
# TESTS: PAIRING
# ==============================================================================

def test_pair_photos_nearest_within_tolerance():
    """Each VIS photo gets the closest NIR photo; photos beyond the tolerance stay unpaired."""
    vis = [
        (Path("VIS_1"), utc(2023, 10, 14, 13, 0, 0)),
        (Path("VIS_2"), utc(2023, 10, 14, 16, 0, 0)),
        (Path("VIS_3"), utc(2023, 10, 14, 19, 0, 0)),
    ]
    nir = [
        (Path("NIR_1"), utc(2023, 10, 14, 13, 0, 46)),
        (Path("NIR_1b"), utc(2023, 10, 14, 13, 3, 0)),
        (Path("NIR_2"), utc(2023, 10, 14, 15, 58, 0)),
        (Path("NIR_3"), utc(2023, 10, 14, 19, 10, 0)),  # 10 min: beyond tolerance
    ]

    pairs = pair_photos(vis, nir, tolerance=timedelta(minutes=5))

    assert [(p.vis_path.name, p.nir_path.name) for p in pairs] == [
        ("VIS_1", "NIR_1"),
        ("VIS_2", "NIR_2"),
    ]
    assert pairs[0].time_diff == timedelta(seconds=46)


def test_pair_photos_is_one_to_one():
    """A NIR photo close to two VIS photos is only used once, by the closest one."""
    vis = [
        (Path("VIS_1"), utc(2023, 10, 14, 13, 0)),
        (Path("VIS_2"), utc(2023, 10, 14, 13, 2)),
    ]
    nir = [(Path("NIR_1"), utc(2023, 10, 14, 13, 1, 30))]

    pairs = pair_photos(vis, nir, tolerance=timedelta(minutes=5))

    assert len(pairs) == 1
    assert pairs[0].vis_path.name == "VIS_2"


def test_save_and_load_pairs_roundtrip(tmp_path):
    """Pairs survive a JSON round trip, including timezone-aware times."""
    pairs = [
        PhotoPair(Path("/raw/VIS/IMG_2078.CR2"), Path("/raw/NIR/IMG_3150.CR2"),
                  utc(2023, 11, 8, 13, 58, 0), utc(2023, 11, 8, 13, 58, 46)),
    ]
    filename = tmp_path / "pairs.json"

    save_pairs(pairs, filename)
    loaded = load_pairs(filename)

    assert loaded == pairs
    assert loaded[0].vis_time_utc.tzinfo is not None
