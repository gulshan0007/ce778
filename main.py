"""
main.py
-------
Main pipeline script for Water Body Extraction from Sentinel-2 imagery.

This script runs the complete workflow:
  1. Load Sentinel-2 GeoTIFF image
  2. Compute NDWI (Normalized Difference Water Index)
  3. Apply threshold to create binary water mask
  4. Post-process mask (blur, morphological operations)
  5. Visualize results (RGB, NDWI, Water Mask)
  6. Save final water mask as PNG

Based on the baseline method described in:
  "Water Body Extraction from Sentinel-2 Imagery with Deep Convolutional Networks"

Usage:
  python main.py
"""

from data_loader import load_sentinel2_image, create_rgb_image
from ndwi import compute_ndwi, apply_threshold, post_process_mask
from visualization import display_results, save_water_mask


def main():
    # =====================================================
    # CONFIGURATION - Change these settings as needed
    # =====================================================
    IMAGE_PATH = "sentinel2_demo.tif"  # Path to your Sentinel-2 GeoTIFF
    NDWI_THRESHOLD = 0.3                # Threshold for water classification
    OUTPUT_PATH = "water_mask.png"      # Output file for the water mask
    # =====================================================

    print("=" * 60)
    print("  Water Body Extraction using NDWI - Sentinel-2")
    print("  Based on: Water Body Extraction with Deep CNN (Baseline)")
    print("=" * 60)

    # --- STEP 1: Load Image ---
    print("\n[STEP 1] Loading Sentinel-2 image...")
    bands = load_sentinel2_image(IMAGE_PATH)
    green = bands['green']
    nir = bands['nir']

    # --- STEP 2: Compute NDWI ---
    print("\n[STEP 2] Computing NDWI...")
    ndwi = compute_ndwi(green, nir)

    # --- STEP 3: Apply Threshold ---
    print("\n[STEP 3] Applying threshold to create water mask...")
    raw_mask = apply_threshold(ndwi, threshold=NDWI_THRESHOLD)

    # --- STEP 4: Post-Processing ---
    print("\n[STEP 4] Post-processing mask...")
    final_mask = post_process_mask(raw_mask)

    # --- STEP 5: Create RGB Image for Visualization ---
    print("\n[STEP 5] Creating RGB composite for visualization...")
    rgb_image = create_rgb_image(bands)

    # --- STEP 6: Display Results ---
    print("\n[STEP 6] Displaying results...")
    display_results(rgb_image, ndwi, final_mask)

    # --- STEP 7: Save Output ---
    print("\n[STEP 7] Saving water mask...")
    save_water_mask(final_mask, OUTPUT_PATH)

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
