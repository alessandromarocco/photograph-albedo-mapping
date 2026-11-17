"""
Batch processing of a photograph time series for Photograph Albedo Mapping (PAM).

Each VIS/NIR pair is georeferenced and processed into albedo products, saved as one
GeoTIFF per acquisition. Already processed acquisitions are skipped, and a failing pair is
reported without stopping the series.
"""

# Standard library imports
import traceback
from pathlib import Path

# Local application imports
from pam.io.results import save_products
from pam.pipeline.albedo import process_stack
from pam.pipeline.georeference import georeference_photos


def result_filename(output_dir, pair):
    """Result file of a photo pair, named after its UTC acquisition time."""
    return Path(output_dir) / f"pam_{pair.vis_time_utc:%Y%m%dT%H%M%SZ}.tif"


def process_pair(context, pair):
    """
    Processes one VIS/NIR photo pair into albedo products.

    Args:
        context (SiteContext): Site context.
        pair (PhotoPair): The pair; the VIS capture time is the acquisition time.

    Returns:
        AlbedoProducts: The products.
    """
    stack = georeference_photos(context, {"vis": pair.vis_path, "nir": pair.nir_path})
    return process_stack(context, stack, pair.vis_time_utc)


def run_batch(context, pairs, output_dir, overwrite=False):
    """
    Processes a series of photo pairs and saves one result GeoTIFF per pair.

    Args:
        context (SiteContext): Site context.
        pairs (list[PhotoPair]): Photo pairs (pam.io.pairing.load_pairs).
        output_dir (str or Path): Output folder (created if needed).
        overwrite (bool): Reprocess pairs whose result file already exists.

    Returns:
        dict: Lists of result files 'done', 'skipped' and of pairs 'failed' (with errors).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"done": [], "skipped": [], "failed": []}

    for i, pair in enumerate(pairs, start=1):
        filename = result_filename(output_dir, pair)
        prefix = f"[{i}/{len(pairs)}] {pair.vis_time_utc:%Y-%m-%d %H:%M} UTC"

        if filename.exists() and not overwrite:
            report["skipped"].append(filename)
            print(f"{prefix}: already processed, skipped")
            continue

        try:
            products = process_pair(context, pair)
            save_products(products, context.dem, filename)
        except Exception as error:
            report["failed"].append((pair, traceback.format_exc()))
            print(f"{prefix}: FAILED ({error})")
            continue

        report["done"].append(filename)
        inverted = products.inversion.inverted.sum()
        print(f"{prefix}: SZA {products.sun.zenith:.1f}°, {inverted} pixels inverted -> {filename.name}")

    return report
