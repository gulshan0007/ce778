"""
ndwi.py
-------
Computes the Normalized Difference Water Index (NDWI) and generates
a binary water mask with post-processing to reduce noise.

NDWI Formula:
    NDWI = (Green - NIR) / (Green + NIR + epsilon)

Why it works:
    - Water ABSORBS Near-Infrared (NIR) light → low NIR values
    - Water REFLECTS Green light → high Green values
    - So for water pixels: Green > NIR → NDWI is positive (close to +1)
    - For land/vegetation: NIR > Green → NDWI is negative
"""

import numpy as np
import cv2


def compute_ndwi(green, nir):
    """
    Compute NDWI from Green and NIR bands.

    NDWI = (Green - NIR) / (Green + NIR + 1e-6)

    The small epsilon (1e-6) prevents division by zero.

    Parameters:
        green (np.ndarray): Normalized Green band (Band 3).
        nir   (np.ndarray): Normalized NIR band (Band 8).

    Returns:
        np.ndarray: NDWI image with values in [-1, +1].
                    Positive values → likely water
                    Negative values → likely land/vegetation
    """
    epsilon = 1e-6  # Small value to avoid division by zero
    ndwi = (green - nir) / (green + nir + epsilon)

    print(f"[INFO] NDWI computed. Range: [{ndwi.min():.4f}, {ndwi.max():.4f}]")

    return ndwi


def apply_threshold(ndwi, threshold=0.3):
    """
    Apply a threshold to NDWI to create a binary water mask.

    Pixels with NDWI > threshold are classified as WATER (1).
    Pixels with NDWI <= threshold are classified as NON-WATER (0).

    Parameters:
        ndwi      (np.ndarray): NDWI image.
        threshold (float)     : Threshold value (default = 0.3).

    Returns:
        np.ndarray: Binary mask (uint8).
                    1 = water, 0 = non-water.
    """
    # Create binary mask: water = 1, non-water = 0
    mask = np.where(ndwi > threshold, 1, 0).astype(np.uint8)

    water_pixels = np.sum(mask == 1)
    total_pixels = mask.size
    water_percent = (water_pixels / total_pixels) * 100

    print(f"[INFO] Threshold applied: {threshold}")
    print(f"[INFO] Water pixels: {water_pixels} / {total_pixels} ({water_percent:.2f}%)")

    return mask


def post_process_mask(mask):
    """
    Clean up the binary water mask using morphological operations.

    Steps:
        1. Gaussian Blur    → Smooth edges and reduce salt-and-pepper noise
        2. Re-threshold     → Convert back to binary after blur
        3. Morphological Opening → Remove small false-positive noise
        4. Morphological Closing → Fill small holes inside water bodies

    Parameters:
        mask (np.ndarray): Raw binary mask (uint8, values 0 or 1).

    Returns:
        np.ndarray: Cleaned binary mask (uint8, values 0 or 1).
    """
    # Step 1: Gaussian blur to smooth the mask
    # Multiply by 255 because OpenCV expects 0-255 range for uint8
    mask_255 = (mask * 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(mask_255, (5, 5), 0)

    # Step 2: Re-threshold after blurring (convert back to binary)
    _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)

    # Step 3: Morphological opening (erosion → dilation)
    # Removes small isolated noise pixels
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # Step 4: Morphological closing (dilation → erosion)
    # Fills small holes inside water bodies
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    # Convert back to 0/1 range
    final_mask = (closed // 255).astype(np.uint8)

    print("[INFO] Post-processing complete (blur + open + close)")

    return final_mask
