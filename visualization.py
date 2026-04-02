"""
visualization.py
-----------------
Displays comprehensive results of the water body extraction pipeline.

Shows comparison between:
  - Original RGB image
  - NDWI and MNDWI index images
  - Water masks from different methods and thresholds
  - Agreement/disagreement between NDWI and MNDWI
"""

import matplotlib.pyplot as plt
import cv2
import numpy as np


def display_results(rgb_image, ndwi_image, mndwi_image,
                    mask_ndwi, mask_mndwi, mask_ndwi_otsu=None):
    """
    Display comprehensive comparison of all water extraction results.

    Shows 2 rows:
      Row 1: RGB, NDWI image, MNDWI image
      Row 2: NDWI mask, MNDWI mask, Agreement map

    Parameters:
        rgb_image     : RGB composite (H, W, 3)
        ndwi_image    : NDWI index (H, W), values [-1, +1]
        mndwi_image   : MNDWI index (H, W), values [-1, +1]
        mask_ndwi     : NDWI binary mask (H, W)
        mask_mndwi    : MNDWI binary mask (H, W)
        mask_ndwi_otsu: NDWI mask with Otsu threshold (optional)
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # --- Row 1: Images ---
    # Panel 1: RGB
    axes[0, 0].imshow(rgb_image)
    axes[0, 0].set_title("Original RGB Image\n(Bands 4, 3, 2)", fontsize=12)
    axes[0, 0].axis('off')

    # Panel 2: NDWI
    im1 = axes[0, 1].imshow(ndwi_image, cmap='RdYlBu', vmin=-1, vmax=1)
    axes[0, 1].set_title("NDWI\n(Green - NIR) / (Green + NIR)", fontsize=12)
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # Panel 3: MNDWI
    im2 = axes[0, 2].imshow(mndwi_image, cmap='RdYlBu', vmin=-1, vmax=1)
    axes[0, 2].set_title("MNDWI\n(Green - SWIR) / (Green + SWIR)", fontsize=12)
    axes[0, 2].axis('off')
    plt.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    # --- Row 2: Masks ---
    # Panel 4: NDWI mask
    axes[1, 0].imshow(mask_ndwi, cmap='Blues', vmin=0, vmax=1)
    axes[1, 0].set_title("NDWI Water Mask\n(threshold = 0.3)", fontsize=12)
    axes[1, 0].axis('off')

    # Panel 5: MNDWI mask
    axes[1, 1].imshow(mask_mndwi, cmap='Blues', vmin=0, vmax=1)
    axes[1, 1].set_title("MNDWI Water Mask\n(threshold = 0.3)", fontsize=12)
    axes[1, 1].axis('off')

    # Panel 6: Agreement map (shows where NDWI & MNDWI agree/disagree)
    agreement = create_agreement_map(mask_ndwi, mask_mndwi)
    axes[1, 2].imshow(agreement)
    axes[1, 2].set_title("Agreement Map\nGreen=Both, Red=NDWI only, "
                         "Yellow=MNDWI only", fontsize=11)
    axes[1, 2].axis('off')

    plt.suptitle(
        "Water Body Extraction: NDWI vs MNDWI Comparison\n"
        "Based on: Billson et al. (2023) - Remote Sensing",
        fontsize=14, fontweight='bold', y=1.02
    )
    plt.tight_layout()
    plt.show()

    print("[INFO] Visualization displayed.")


def display_threshold_comparison(ndwi_image, thresholds=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]):
    """
    Show how different thresholds affect water detection.
    Demonstrates why threshold selection matters.

    Parameters:
        ndwi_image  : NDWI index image (H, W)
        thresholds  : List of threshold values to compare
    """
    n = len(thresholds)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))

    for i, thresh in enumerate(thresholds):
        mask = np.where(ndwi_image > thresh, 1, 0).astype(np.uint8)
        water_pct = np.sum(mask) / mask.size * 100
        axes[i].imshow(mask, cmap='Blues', vmin=0, vmax=1)
        axes[i].set_title(f"Threshold = {thresh}\n"
                          f"Water: {water_pct:.1f}%", fontsize=11)
        axes[i].axis('off')

    plt.suptitle("Effect of Threshold on Water Detection (NDWI)",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

    print("[INFO] Threshold comparison displayed.")


def create_agreement_map(mask_ndwi, mask_mndwi):
    """
    Create a color-coded agreement map between NDWI and MNDWI masks.

    Colors:
      - Green  (0,255,0)  : Both detect water (agreement)
      - Red    (255,0,0)  : Only NDWI detects water
      - Yellow (255,255,0): Only MNDWI detects water
      - Black  (0,0,0)    : Both say non-water (agreement)

    Parameters:
        mask_ndwi  (np.ndarray): NDWI binary mask.
        mask_mndwi (np.ndarray): MNDWI binary mask.

    Returns:
        np.ndarray: RGB agreement map (H, W, 3), uint8.
    """
    h, w = mask_ndwi.shape
    agreement = np.zeros((h, w, 3), dtype=np.uint8)

    # Both detect water → Green
    both = (mask_ndwi == 1) & (mask_mndwi == 1)
    agreement[both] = [0, 200, 0]

    # Only NDWI → Red
    only_ndwi = (mask_ndwi == 1) & (mask_mndwi == 0)
    agreement[only_ndwi] = [200, 0, 0]

    # Only MNDWI → Yellow
    only_mndwi = (mask_ndwi == 0) & (mask_mndwi == 1)
    agreement[only_mndwi] = [200, 200, 0]

    # Both non-water → dark gray (for visibility)
    neither = (mask_ndwi == 0) & (mask_mndwi == 0)
    agreement[neither] = [30, 30, 30]

    return agreement


def save_water_mask(water_mask, output_path="water_mask.png"):
    """
    Save the final water mask as a PNG image.

    Parameters:
        water_mask  (np.ndarray): Binary water mask (H, W), values 0 or 1.
        output_path (str)       : File path to save the PNG.
    """
    mask_to_save = (water_mask * 255).astype(np.uint8)
    cv2.imwrite(output_path, mask_to_save)
    print(f"[INFO] Water mask saved to: {output_path}")
