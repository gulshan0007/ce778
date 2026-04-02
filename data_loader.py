"""
data_loader.py
--------------
Loads a Sentinel-2 GeoTIFF image using rasterio.
Extracts individual bands and normalizes pixel values to [0, 1].

Supports two formats:
  - Full Sentinel-2 (13 bands): reads B2, B3, B4, B8 by position
  - Downloaded demo (4 bands):  reads Blue, Green, Red, NIR as bands 1-4

Sentinel-2 Band Reference (full product):
  Band 2 = Blue    | Band 3 = Green
  Band 4 = Red     | Band 8 = NIR (Near-Infrared)
"""

import numpy as np
import rasterio


def load_sentinel2_image(filepath):
    """
    Load a Sentinel-2 GeoTIFF image.

    Automatically detects if the image is:
      - A full Sentinel-2 product (8+ bands) → reads bands 2, 3, 4, 8
      - A 4-band subset (from download script) → reads bands 1, 2, 3, 4

    Parameters:
        filepath (str): Path to the .tif file.

    Returns:
        dict: Dictionary containing:
            - 'green'  : Green band, float, normalized [0, 1]
            - 'nir'    : NIR band, float, normalized [0, 1]
            - 'red'    : Red band, float, normalized [0, 1]
            - 'blue'   : Blue band, float, normalized [0, 1]
            - 'profile': Rasterio profile (metadata) of the image
    """
    with rasterio.open(filepath) as src:
        num_bands = src.count
        print(f"[INFO] Number of bands in image: {num_bands}")

        if num_bands >= 8:
            # Full Sentinel-2 product: standard band numbering
            blue  = src.read(2).astype(np.float32)   # Band 2 = Blue
            green = src.read(3).astype(np.float32)   # Band 3 = Green
            red   = src.read(4).astype(np.float32)   # Band 4 = Red
            nir   = src.read(8).astype(np.float32)   # Band 8 = NIR
        elif num_bands == 4:
            # 4-band subset (from download_demo_image.py)
            # Order: Blue, Green, Red, NIR
            blue  = src.read(1).astype(np.float32)   # Band 1 = Blue
            green = src.read(2).astype(np.float32)   # Band 2 = Green
            red   = src.read(3).astype(np.float32)   # Band 3 = Red
            nir   = src.read(4).astype(np.float32)   # Band 4 = NIR
        elif num_bands == 3:
            # 3-band RGB only (no NIR) — limited support
            blue  = src.read(1).astype(np.float32)
            green = src.read(2).astype(np.float32)
            red   = src.read(3).astype(np.float32)
            nir   = np.zeros_like(green)  # No NIR available
            print("[WARNING] Only 3 bands found. NIR set to zeros. NDWI may not work correctly.")
        else:
            raise ValueError(
                f"Unsupported number of bands: {num_bands}. "
                f"Expected 4 (demo subset) or 8+ (full Sentinel-2). "
                f"Use download_demo_image.py to get a proper demo image."
            )

        profile = src.profile  # Save metadata for later use

    # --- Normalize each band to [0, 1] ---
    blue  = normalize(blue)
    green = normalize(green)
    red   = normalize(red)
    nir   = normalize(nir)

    print(f"[INFO] Image loaded successfully: {filepath}")
    print(f"[INFO] Image shape: {green.shape}")

    return {
        'green': green,
        'nir': nir,
        'red': red,
        'blue': blue,
        'profile': profile
    }


def normalize(band):
    """
    Normalize a single band to [0, 1] range.

    Uses min-max normalization:
        normalized = (band - min) / (max - min)

    Parameters:
        band (np.ndarray): Raw band values.

    Returns:
        np.ndarray: Normalized band in [0, 1].
    """
    band_min = band.min()
    band_max = band.max()

    # Avoid division by zero if the band is constant
    if band_max - band_min == 0:
        return np.zeros_like(band)

    return (band - band_min) / (band_max - band_min)


def create_rgb_image(bands):
    """
    Create an RGB composite image from Red, Green, Blue bands.
    Used for natural-color visualization (Bands 4, 3, 2).

    Parameters:
        bands (dict): Dictionary from load_sentinel2_image().

    Returns:
        np.ndarray: RGB image with shape (H, W, 3), values in [0, 1].
    """
    # Stack bands: Red (Band 4), Green (Band 3), Blue (Band 2)
    rgb = np.stack([bands['red'], bands['green'], bands['blue']], axis=-1)

    # Clip to [0, 1] for safe display
    rgb = np.clip(rgb, 0, 1)

    return rgb
