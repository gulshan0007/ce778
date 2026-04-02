"""
main.py
-------
Main pipeline for Water Body Extraction from Sentinel-2 imagery.

Implements the traditional index-based baseline methods described in:
  Billson et al. (2023) "Water Body Extraction from Sentinel-2 Imagery
  with Deep Convolutional Networks and Pixelwise Category Transplantation"
  Remote Sensing, 15(5), 1253.

Methods implemented:
  1. NDWI  (Normalized Difference Water Index) — McFeeters, 1996
  2. MNDWI (Modified NDWI) — Xu, 2006
  3. Otsu's automatic thresholding
  4. Morphological post-processing

Pipeline:
  1. Load Sentinel-2 GeoTIFF (Green, NIR, SWIR bands)
  2. Compute NDWI and MNDWI
  3. Apply thresholds (fixed + Otsu's automatic)
  4. Post-process masks
  5. Compare methods using accuracy metrics
  6. Visualize all results
  7. Save output

Usage:
    python main.py
"""

from data_loader import load_sentinel2_image, create_rgb_image
from ndwi import (compute_ndwi, compute_mndwi,
                  apply_threshold, otsu_threshold, post_process_mask)
from visualization import (display_results, display_threshold_comparison,
                           save_water_mask)
from accuracy import (compute_metrics, print_metrics,
                      print_comparison_table, compare_masks_summary)


def main():
    # =====================================================
    # CONFIGURATION
    # =====================================================
    IMAGE_PATH = "sentinel2_demo.tif"   # Sentinel-2 GeoTIFF
    NDWI_THRESHOLD = 0.3                # Fixed threshold
    OUTPUT_NDWI = "water_mask_ndwi.png"
    OUTPUT_MNDWI = "water_mask_mndwi.png"
    # =====================================================

    print("=" * 65)
    print("  Water Body Extraction using NDWI & MNDWI — Sentinel-2")
    print("  Paper: Billson et al. (2023), Remote Sensing 15(5)")
    print("  Method: Traditional index-based baseline")
    print("=" * 65)

    # ─────────────────────────────────────────────────────
    # STEP 1: Load Image
    # ─────────────────────────────────────────────────────
    print("\n[STEP 1] Loading Sentinel-2 image...")
    bands = load_sentinel2_image(IMAGE_PATH)
    green = bands['green']
    nir = bands['nir']
    swir = bands['swir']

    # ─────────────────────────────────────────────────────
    # STEP 2: Compute Water Indices
    # ─────────────────────────────────────────────────────
    print("\n[STEP 2] Computing water indices...")

    # NDWI: (Green - NIR) / (Green + NIR)
    ndwi = compute_ndwi(green, nir)

    # MNDWI: (Green - SWIR) / (Green + SWIR)
    if swir is not None:
        mndwi = compute_mndwi(green, swir)
    else:
        print("[WARNING] SWIR not available. Skipping MNDWI.")
        mndwi = ndwi  # Fallback to NDWI

    # ─────────────────────────────────────────────────────
    # STEP 3: Apply Thresholds
    # ─────────────────────────────────────────────────────
    print("\n[STEP 3] Applying thresholds...")

    # Fixed threshold = 0.3
    mask_ndwi = apply_threshold(ndwi, NDWI_THRESHOLD, "NDWI")
    mask_mndwi = apply_threshold(mndwi, NDWI_THRESHOLD, "MNDWI")

    # Otsu's automatic threshold
    mask_ndwi_otsu, otsu_thresh_ndwi = otsu_threshold(ndwi, "NDWI")
    mask_mndwi_otsu, otsu_thresh_mndwi = otsu_threshold(mndwi, "MNDWI")

    # ─────────────────────────────────────────────────────
    # STEP 4: Post-Processing
    # ─────────────────────────────────────────────────────
    print("\n[STEP 4] Post-processing masks...")

    mask_ndwi_clean = post_process_mask(mask_ndwi)
    mask_mndwi_clean = post_process_mask(mask_mndwi)

    # ─────────────────────────────────────────────────────
    # STEP 5: Compare NDWI vs MNDWI
    # ─────────────────────────────────────────────────────
    print("\n[STEP 5] Comparing methods...")

    compare_masks_summary(mask_ndwi_clean, mask_mndwi_clean)

    # Cross-comparison metrics (using MNDWI as reference)
    metrics_ndwi_vs_mndwi = compute_metrics(
        mask_mndwi_clean, mask_ndwi_clean,
        "MNDWI", "NDWI"
    )
    print_metrics(metrics_ndwi_vs_mndwi,
                  "NDWI vs MNDWI Agreement (MNDWI as reference)")

    # ─────────────────────────────────────────────────────
    # STEP 6: Print Paper Comparison Table
    # ─────────────────────────────────────────────────────
    print("\n[STEP 6] Comparison with paper results...")

    print_comparison_table({
        # Our results (IoU between NDWI and MNDWI masks)
        "NDWI (ours, t=0.3)": metrics_ndwi_vs_mndwi,
        # Paper's reported results (Table 2)
        "NDWI (paper)": 3.28,
        "MNDWI (paper)": 10.44,
        "R2U-Net (paper)": 75.42,
        "R2U-Net+PCT (paper)": 76.024,
    })

    print("\n  NOTE: Paper IoU values are computed against ground-truth labels.")
    print("  Our values are cross-method comparisons (no ground truth).")
    print("  Paper shows CNN >> Index methods for complex scenes.")

    # ─────────────────────────────────────────────────────
    # STEP 7: Create RGB for Visualization
    # ─────────────────────────────────────────────────────
    print("\n[STEP 7] Preparing visualization...")
    rgb_image = create_rgb_image(bands)

    # ─────────────────────────────────────────────────────
    # STEP 8: Display All Results
    # ─────────────────────────────────────────────────────
    print("\n[STEP 8] Displaying results...")
    display_results(rgb_image, ndwi, mndwi,
                    mask_ndwi_clean, mask_mndwi_clean)

    # Show threshold sensitivity analysis
    print("\n[STEP 8b] Showing threshold sensitivity...")
    display_threshold_comparison(ndwi, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])

    # ─────────────────────────────────────────────────────
    # STEP 9: Save Outputs
    # ─────────────────────────────────────────────────────
    print("\n[STEP 9] Saving outputs...")
    save_water_mask(mask_ndwi_clean, OUTPUT_NDWI)
    save_water_mask(mask_mndwi_clean, OUTPUT_MNDWI)

    # ─────────────────────────────────────────────────────
    # SUMMARY
    # ─────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  PIPELINE COMPLETE")
    print("=" * 65)
    print(f"  NDWI mask  saved to : {OUTPUT_NDWI}")
    print(f"  MNDWI mask saved to : {OUTPUT_MNDWI}")
    print(f"  NDWI Otsu threshold : {otsu_thresh_ndwi:.4f}")
    print(f"  MNDWI Otsu threshold: {otsu_thresh_mndwi:.4f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
