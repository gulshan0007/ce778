"""
ndwi.py
-------
Computes water indices (NDWI and MNDWI) and generates binary water masks
with post-processing and automatic thresholding.

Indices implemented:
  NDWI  = (Green - NIR)  / (Green + NIR  + ε)  [McFeeters, 1996]
  MNDWI = (Green - SWIR) / (Green + SWIR + ε)  [Xu, 2006]

The paper (Billson et al., 2023) uses both NDWI and MNDWI as baseline
methods for comparison against their CNN approach.

Why NDWI works:
  - Water ABSORBS NIR light → low NIR values
  - Water REFLECTS Green light → high Green values
  - So for water: Green > NIR → NDWI is positive (close to +1)

Why MNDWI improves on NDWI:
  - SWIR is more strongly absorbed by water than NIR
  - MNDWI reduces false positives from built-up areas
  - Built-up areas reflect more SWIR than NIR, so MNDWI suppresses them
"""

import numpy as np
import cv2


def compute_ndwi(green, nir):
    """
    Compute NDWI (Normalized Difference Water Index).

    NDWI = (Green - NIR) / (Green + NIR + 1e-6)

    Reference: McFeeters (1996)

    Parameters:
        green (np.ndarray): Normalized Green band (Band 3).
        nir   (np.ndarray): Normalized NIR band (Band 8).

    Returns:
        np.ndarray: NDWI image, values in [-1, +1].
    """
    epsilon = 1e-6
    ndwi = (green - nir) / (green + nir + epsilon)
    print(f"[INFO] NDWI computed. Range: [{ndwi.min():.4f}, {ndwi.max():.4f}]")
    return ndwi


def compute_mndwi(green, swir):
    """
    Compute MNDWI (Modified Normalized Difference Water Index).

    MNDWI = (Green - SWIR) / (Green + SWIR + 1e-6)

    MNDWI improves on NDWI by:
      - Suppressing built-up area noise (cities reflect SWIR)
      - Providing better contrast for water bodies

    Reference: Xu (2006)

    Parameters:
        green (np.ndarray): Normalized Green band (Band 3).
        swir  (np.ndarray): Normalized SWIR band (Band 11).

    Returns:
        np.ndarray: MNDWI image, values in [-1, +1].
    """
    epsilon = 1e-6
    mndwi = (green - swir) / (green + swir + epsilon)
    print(f"[INFO] MNDWI computed. Range: [{mndwi.min():.4f}, {mndwi.max():.4f}]")
    return mndwi


def apply_threshold(index_image, threshold=0.3, index_name="Index"):
    """
    Apply a fixed threshold to a water index to create a binary mask.

    Pixels with index > threshold → WATER (1)
    Pixels with index <= threshold → NON-WATER (0)

    Parameters:
        index_image (np.ndarray): Water index image (NDWI or MNDWI).
        threshold   (float)     : Threshold value.
        index_name  (str)       : Name for logging.

    Returns:
        np.ndarray: Binary mask (uint8), 1 = water, 0 = non-water.
    """
    mask = np.where(index_image > threshold, 1, 0).astype(np.uint8)

    water_pixels = np.sum(mask == 1)
    total_pixels = mask.size
    water_percent = (water_pixels / total_pixels) * 100

    print(f"[INFO] {index_name} threshold: {threshold}")
    print(f"[INFO] {index_name} water pixels: {water_pixels}/{total_pixels} "
          f"({water_percent:.2f}%)")

    return mask


def otsu_threshold(index_image, index_name="Index"):
    """
    Apply Otsu's automatic thresholding to find the optimal threshold.

    Instead of using a hardcoded threshold (like 0.3), Otsu's method
    automatically finds the threshold that minimizes intra-class variance.
    This adapts to different scenes and lighting conditions.

    Parameters:
        index_image (np.ndarray): Water index image (NDWI or MNDWI).
        index_name  (str)       : Name for logging.

    Returns:
        tuple: (binary_mask, optimal_threshold)
            - binary_mask: uint8 mask, 1 = water, 0 = non-water
            - optimal_threshold: the automatically determined threshold
    """
    # Normalize index from [-1, +1] to [0, 255] for OpenCV's Otsu
    normalized = ((index_image + 1) / 2 * 255).astype(np.uint8)

    # Apply Otsu's method
    otsu_val, binary = cv2.threshold(
        normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Convert Otsu threshold back to original [-1, +1] scale
    optimal_threshold = (otsu_val / 255) * 2 - 1

    # Convert mask to 0/1
    mask = (binary // 255).astype(np.uint8)

    water_pixels = np.sum(mask == 1)
    total_pixels = mask.size
    water_percent = (water_pixels / total_pixels) * 100

    print(f"[INFO] {index_name} Otsu threshold: {optimal_threshold:.4f}")
    print(f"[INFO] {index_name} Otsu water pixels: {water_pixels}/{total_pixels} "
          f"({water_percent:.2f}%)")

    return mask, optimal_threshold


def post_process_mask(mask):
    """
    Clean up the binary water mask using morphological operations.

    Steps:
        1. Gaussian Blur → Smooth edges, reduce salt-and-pepper noise
        2. Re-threshold  → Convert back to binary after blur
        3. Morphological Opening → Remove small false-positive noise
        4. Morphological Closing → Fill small holes inside water bodies

    Parameters:
        mask (np.ndarray): Raw binary mask (uint8, values 0 or 1).

    Returns:
        np.ndarray: Cleaned binary mask (uint8, values 0 or 1).
    """
    # Scale to 0-255 for OpenCV
    mask_255 = (mask * 255).astype(np.uint8)

    # Step 1: Gaussian blur
    blurred = cv2.GaussianBlur(mask_255, (5, 5), 0)

    # Step 2: Re-threshold
    _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    # Step 3: Morphological opening (remove small noise)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # Step 4: Morphological closing (fill small holes)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    # Convert back to 0/1
    final_mask = (closed // 255).astype(np.uint8)

    print("[INFO] Post-processing complete (blur → open → close)")
    return final_mask
