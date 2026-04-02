"""
visualization.py
-----------------
Displays the results of the water body extraction pipeline
using matplotlib. Shows three panels side by side:
  1. Original RGB image (Bands 4, 3, 2)
  2. NDWI grayscale image
  3. Final binary water mask
"""

import matplotlib.pyplot as plt
import cv2
import numpy as np


def display_results(rgb_image, ndwi_image, water_mask):
    """
    Display three images side by side using matplotlib.

    Parameters:
        rgb_image  (np.ndarray): RGB composite (H, W, 3), values [0, 1].
        ndwi_image (np.ndarray): NDWI image (H, W), values [-1, +1].
        water_mask (np.ndarray): Binary water mask (H, W), values 0 or 1.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # --- Panel 1: Original RGB Image ---
    axes[0].imshow(rgb_image)
    axes[0].set_title("Original RGB Image\n(Bands 4, 3, 2)", fontsize=13)
    axes[0].axis('off')

    # --- Panel 2: NDWI Image (grayscale) ---
    im = axes[1].imshow(ndwi_image, cmap='RdYlBu', vmin=-1, vmax=1)
    axes[1].set_title("NDWI Image\n(Blue = Water, Red = Land)", fontsize=13)
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # --- Panel 3: Final Water Mask ---
    axes[2].imshow(water_mask, cmap='Blues', vmin=0, vmax=1)
    axes[2].set_title("Water Mask\n(White = Water, Dark = Non-Water)", fontsize=13)
    axes[2].axis('off')

    plt.suptitle("Water Body Extraction using NDWI - Sentinel-2",
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()

    print("[INFO] Visualization displayed successfully.")


def save_water_mask(water_mask, output_path="water_mask.png"):
    """
    Save the final water mask as a PNG image.

    The mask is scaled from [0, 1] to [0, 255] for proper PNG output.

    Parameters:
        water_mask  (np.ndarray): Binary water mask (H, W), values 0 or 1.
        output_path (str)       : File path to save the PNG.
    """
    # Scale 0/1 → 0/255 for saving as image
    mask_to_save = (water_mask * 255).astype(np.uint8)

    # Save using OpenCV
    cv2.imwrite(output_path, mask_to_save)

    print(f"[INFO] Water mask saved to: {output_path}")
