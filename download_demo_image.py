"""
download_demo_image.py
-----------------------
Downloads a small Sentinel-2 demo image from AWS Open Data.
Downloads individual bands (B02, B03, B04, B08, B11) and combines
them into a single multi-band GeoTIFF for use with the pipeline.

Bands downloaded:
  B02 (Blue)  - 10m resolution
  B03 (Green) - 10m resolution
  B04 (Red)   - 10m resolution
  B08 (NIR)   - 10m resolution
  B11 (SWIR)  - 20m resolution (upsampled to 10m)

Scene: S2A_36NZF_20230630_0_L2A (Kenya region with water bodies)
Source: AWS Sentinel-2 L2A COGs (Public, no authentication required).

Usage:
    python download_demo_image.py
"""

import os
import numpy as np
import cv2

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

    Downloads bands: B02 (Blue), B03 (Green), B04 (Red), B08 (NIR), B11 (SWIR)
    from a verified scene that contains water bodies.

    Note: B11 (SWIR) is 20m resolution, so we download a proportionally
    smaller window and upsample it to match the 10m bands.
    """
    # ---------------------------------------------------------
    # Scene: S2A_36NZF_20230630_0_L2A
    # Location: Kenya region (includes water bodies)
    # Water percentage: ~2.24% (confirmed by metadata)
    # URLs verified via Earth Search STAC API
    # ---------------------------------------------------------
    base_url = (
        "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"
        "sentinel-s2-l2a-cogs/36/N/ZF/2023/6/"
        "S2A_36NZF_20230630_0_L2A"
    )

    # 10m resolution bands (B02, B03, B04, B08)
    bands_10m = {
        'B02': f"{base_url}/B02.tif",  # Blue
        'B03': f"{base_url}/B03.tif",  # Green
        'B04': f"{base_url}/B04.tif",  # Red
        'B08': f"{base_url}/B08.tif",  # NIR
    }

    # 20m resolution bands (B11 = SWIR)
    bands_20m = {
        'B11': f"{base_url}/B11.tif",  # SWIR (for MNDWI)
    }

    # Window for 10m bands: 512x512 pixels (5.12km x 5.12km)
    window_10m = Window(col_off=4000, row_off=5000, width=512, height=512)

    # Window for 20m bands: half the offset and size (since pixel is 2x larger)
    window_20m = Window(col_off=2000, row_off=2500, width=256, height=256)

    print("[INFO] Downloading Sentinel-2 bands from AWS Open Data...")
    print(f"[INFO] Scene: S2A_36NZF_20230630_0_L2A")
    print(f"[INFO] Window: 512x512 pixels (5.12km x 5.12km)")
    print("[INFO] This may take 1-2 minutes depending on your connection.\n")

    bands_data = {}
    profile = None

    # --- Download 10m resolution bands ---
    for band_name, url in bands_10m.items():
        print(f"  Downloading {band_name} (10m)... ", end="", flush=True)
        try:
            with rasterio.open(url) as src:
                data = src.read(1, window=window_10m)
                if profile is None:
                    profile = src.profile.copy()
                    profile.update(
                        transform=src.window_transform(window_10m),
                        width=window_10m.width,
                        height=window_10m.height,
                        count=5,  # 5 bands: Blue, Green, Red, NIR, SWIR
                        driver='GTiff',
                        dtype='uint16'
                    )
                bands_data[band_name] = data
                print(f"OK  (shape: {data.shape}, "
                      f"min: {data.min()}, max: {data.max()})")
        except Exception as e:
            print(f"FAILED: {e}")
            raise

    # --- Download 20m resolution bands (upsample to 10m) ---
    for band_name, url in bands_20m.items():
        print(f"  Downloading {band_name} (20m → upsample to 10m)... ",
              end="", flush=True)
        try:
            with rasterio.open(url) as src:
                data_20m = src.read(1, window=window_20m)
                # Upsample from 256x256 (20m) to 512x512 (10m)
                # Using bilinear interpolation (same as the paper)
                data = cv2.resize(
                    data_20m.astype(np.float32),
                    (512, 512),
                    interpolation=cv2.INTER_LINEAR
                ).astype(np.uint16)
                bands_data[band_name] = data
                print(f"OK  (original: {data_20m.shape} → "
                      f"upsampled: {data.shape})")
        except Exception as e:
            print(f"FAILED: {e}")
            raise

    # Save all 5 bands into a single GeoTIFF
    # Band order: B02, B03, B04, B08, B11 → bands 1, 2, 3, 4, 5
    print(f"\n[INFO] Saving 5-band GeoTIFF to: {output_path}")
    with rasterio.open(output_path, 'w', **profile) as dst:
        dst.write(bands_data['B02'], 1)  # Band 1 = Blue (B02)
        dst.write(bands_data['B03'], 2)  # Band 2 = Green (B03)
        dst.write(bands_data['B04'], 3)  # Band 3 = Red (B04)
        dst.write(bands_data['B08'], 4)  # Band 4 = NIR (B08)
        dst.write(bands_data['B11'], 5)  # Band 5 = SWIR (B11)

        dst.set_band_description(1, "Blue (B02)")
        dst.set_band_description(2, "Green (B03)")
        dst.set_band_description(3, "Red (B04)")
        dst.set_band_description(4, "NIR (B08)")
        dst.set_band_description(5, "SWIR (B11)")

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\n[INFO] Download complete!")
    print(f"[INFO] File size: {file_size_mb:.2f} MB")
    print(f"[INFO] Image: {window_10m.width} x {window_10m.height} pixels")
    print(f"[INFO] Bands: Blue, Green, Red, NIR, SWIR (5 total)")
    print(f"\n[INFO] Now run:  python main.py")

    return output_path


if __name__ == "__main__":
    download_demo_image()
