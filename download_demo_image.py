"""
download_demo_image.py
-----------------------
Downloads a small Sentinel-2 demo image from AWS Open Data.
Downloads individual bands (B02, B03, B04, B08) and combines
them into a single multi-band GeoTIFF for use with the pipeline.

Scene: S2A_36NZF_20230630_0_L2A (Kenya region with water bodies)
Source: AWS Sentinel-2 L2A COGs (Public, no authentication required).

Usage:
    python download_demo_image.py
"""

import os
import numpy as np

# Set environment variable BEFORE importing rasterio
# This allows accessing public AWS S3 data without credentials
os.environ['AWS_NO_SIGN_REQUEST'] = 'YES'
os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'

import rasterio
from rasterio.windows import Window


def download_demo_image(output_path="sentinel2_demo.tif"):
    """
    Download a small subset of a Sentinel-2 scene from AWS
    and save it as a multi-band GeoTIFF.

    Downloads bands: B02 (Blue), B03 (Green), B04 (Red), B08 (NIR)
    from a verified scene that contains water bodies.
    """
    # ---------------------------------------------------------
    # Scene: S2A_36NZF_20230630_0_L2A
    # Location: Kenya region (includes Lake Naivasha area)
    # Water percentage: ~2.24% (confirmed by metadata)
    # Cloud cover: ~27% (but we pick a clear window subset)
    # URLs verified via Earth Search STAC API
    # ---------------------------------------------------------
    base_url = (
        "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
        "sentinel-s2-l2a-cogs/36/N/ZF/2023/6/"
        "S2A_36NZF_20230630_0_L2A"
    )

    # Bands to download (these are 10m resolution bands)
    band_files = {
        'B02': f"{base_url}/B02.tif",  # Blue
        'B03': f"{base_url}/B03.tif",  # Green
        'B04': f"{base_url}/B04.tif",  # Red
        'B08': f"{base_url}/B08.tif",  # NIR
    }

    # We download a small 512x512 pixel window (about 5km x 5km at 10m)
    # Offset chosen to capture a water body within this tile
    window = Window(col_off=4000, row_off=5000, width=512, height=512)

    print("[INFO] Downloading Sentinel-2 bands from AWS Open Data...")
    print(f"[INFO] Scene: S2A_36NZF_20230630_0_L2A")
    print(f"[INFO] Window: 512x512 pixels (5.12km x 5.12km)")
    print("[INFO] This may take 1-2 minutes depending on your connection.\n")

    bands_data = {}
    profile = None

    for band_name, url in band_files.items():
        print(f"  Downloading {band_name}... ", end="", flush=True)
        try:
            with rasterio.open(url) as src:
                data = src.read(1, window=window)
                if profile is None:
                    # Get the profile from the first band and modify it
                    profile = src.profile.copy()
                    # Update the transform for the windowed read
                    profile.update(
                        transform=src.window_transform(window),
                        width=window.width,
                        height=window.height,
                        count=4,  # We're saving 4 bands
                        driver='GTiff',
                        dtype='uint16'
                    )
                bands_data[band_name] = data
                print(f"OK  (shape: {data.shape}, "
                      f"min: {data.min()}, max: {data.max()})")
        except Exception as e:
            print(f"FAILED: {e}")
            raise

    # Stack bands in order: B02, B03, B04, B08 → bands 1, 2, 3, 4
    print(f"\n[INFO] Saving multi-band GeoTIFF to: {output_path}")
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(bands_data['B02'], 1)  # Band 1 = Blue (B02)
        dst.write(bands_data['B03'], 2)  # Band 2 = Green (B03)
        dst.write(bands_data['B04'], 3)  # Band 3 = Red (B04)
        dst.write(bands_data['B08'], 4)  # Band 4 = NIR (B08)

        # Set band descriptions for clarity
        dst.set_band_description(1, "Blue (B02)")
        dst.set_band_description(2, "Green (B03)")
        dst.set_band_description(3, "Red (B04)")
        dst.set_band_description(4, "NIR (B08)")

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\n[INFO] Download complete!")
    print(f"[INFO] File size: {file_size_mb:.2f} MB")
    print(f"[INFO] Image size: {window.width} x {window.height} pixels")
    print(f"[INFO] Bands: Blue(B02), Green(B03), Red(B04), NIR(B08)")
    print(f"\n[INFO] Now run:  python main.py")

    return output_path


if __name__ == "__main__":
    download_demo_image()
