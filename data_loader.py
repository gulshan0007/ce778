"""
data_loader.py
--------------
Loads a Sentinel-2 GeoTIFF image using rasterio.
Extracts individual bands and normalizes pixel values to [0, 1].

Supports two formats:
  - Full Sentinel-2 (13 bands): reads B2, B3, B4, B8, B11 by position
  - Downloaded demo (5 bands):  reads Blue, Green, Red, NIR, SWIR as bands 1-5
  - Downloaded demo (4 bands):  reads Blue, Green, Red, NIR as bands 1-4

Sentinel-2 Band Reference (full product):
  Band 2  = Blue  (490nm)  | Band 3  = Green (560nm)
  Band 4  = Red   (665nm)  | Band 8  = NIR   (842nm)
  Band 11 = SWIR  (1610nm)
"""

import numpy as np
import rasterio


def load_sentinel2_image(filepath):
    """
    Load a Sentinel-2 GeoTIFF image.

    Automatically detects the number of bands and maps them appropriately.

    Parameters:
        filepath (str): Path to the .tif file.

    Returns:
        dict: Dictionary containing:
            - 'green' : Green band, float, normalized [0, 1]
            - 'nir'   : NIR band, float, normalized [0, 1]
            - 'red'   : Red band, float, normalized [0, 1]
            - 'blue'  : Blue band, float, normalized [0, 1]
            - 'swir'  : SWIR band, float, normalized [0, 1] (if available)
            - 'profile': Rasterio profile (metadata)
    """
    with rasterio.open(filepath) as src:
        num_bands = src.count
        print(f"[INFO] Number of bands in image: {num_bands}")

        if num_bands >= 11:
            # Full Sentinel-2 product: standard band numbering
            blue  = src.read(2).astype(np.float32)
            green = src.read(3).astype(np.float32)
            red   = src.read(4).astype(np.float32)
            nir   = src.read(8).astype(np.float32)
            swir  = src.read(11).astype(np.float32)
        elif num_bands == 5:
            # 5-band subset (from download_demo_image.py)
            # Order: Blue, Green, Red, NIR, SWIR
            blue  = src.read(1).astype(np.float32)
            green = src.read(2).astype(np.float32)
            red   = src.read(3).astype(np.float32)
            nir   = src.read(4).astype(np.float32)
            swir  = src.read(5).astype(np.float32)
        elif num_bands == 4:
            # 4-band subset (Blue, Green, Red, NIR — no SWIR)
            blue  = src.read(1).astype(np.float32)
            green = src.read(2).astype(np.float32)
            red   = src.read(3).astype(np.float32)
            nir   = src.read(4).astype(np.float32)
            swir  = None
            print("[WARNING] No SWIR band available. MNDWI will not work.")
        else:
            raise ValueError(
                f"Unsupported number of bands: {num_bands}. "
                f"Expected 4, 5, or 11+. "
                f"Use download_demo_image.py to get a proper demo image."
            )

        profile = src.profile

    # --- Normalize each band to [0, 1] ---
    blue  = normalize(blue)
    green = normalize(green)
    red   = normalize(red)
    nir   = normalize(nir)
    if swir is not None:
        swir = normalize(swir)

    print(f"[INFO] Image loaded: {filepath}")
    print(f"[INFO] Shape: {green.shape}")
    print(f"[INFO] SWIR available: {'Yes' if swir is not None else 'No'}")

    return {
        'green': green,
        'nir': nir,
        'red': red,
        'blue': blue,
        'swir': swir,
        'profile': profile
    }


def normalize(band):
    """
    Normalize a single band to [0, 1] range using min-max normalization.

    Parameters:
        band (np.ndarray): Raw band values.

    Returns:
        np.ndarray: Normalized band in [0, 1].
    """
    band_min = band.min()
    band_max = band.max()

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
    rgb = np.stack([bands['red'], bands['green'], bands['blue']], axis=-1)
    rgb = np.clip(rgb, 0, 1)
    return rgb
