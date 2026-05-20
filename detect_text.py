#!/usr/bin/env python3
"""
Text Block Detection using MSER (Maximally Stable Extremal Regions)
This script detects text regions/blocks in an image containing printed text,
annotates them, and saves the result.
"""

import cv2
import numpy as np
import argparse
import os

def detect_text_blocks(image_path, output_path, mser_params, morph_kernel_size, filter_params):
    # 1. Load image
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        return False

    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image at {image_path}")
        return False

    print(f"Loaded image: {image_path} with shape {img.shape}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Initialize MSER detector
    # _delta: step size between threshold levels (default 5)
    # _min_area: prune area smaller than this (default 60)
    # _max_area: prune area larger than this (default 14400)
    # _max_variation: prune area with variation larger than this (default 0.25)
    mser = cv2.MSER_create(
        delta=mser_params.get('delta', 5),
        min_area=mser_params.get('min_area', 30),
        max_area=mser_params.get('max_area', 14400),
        max_variation=mser_params.get('max_variation', 0.25)
    )

    # 3. Detect regions
    print("Running MSER region detection...")
    regions, bboxes = mser.detectRegions(gray)
    print(f"Initially detected {len(bboxes)} raw MSER regions.")

    # 4. Filter component bounding boxes to keep only character-like boxes
    filtered_bboxes = []
    min_w = filter_params.get('min_w', 2)
    max_w = filter_params.get('max_w', 100)
    min_h = filter_params.get('min_h', 5)
    max_h = filter_params.get('max_h', 100)
    min_aspect = filter_params.get('min_aspect', 0.1)
    max_aspect = filter_params.get('max_aspect', 3.0)

    for bbox in bboxes:
        x, y, w, h = bbox
        aspect_ratio = w / float(h)
        
        # Apply filters to exclude noise (e.g. too big, too small, or weird shapes)
        if (min_w <= w <= max_w) and (min_h <= h <= max_h) and (min_aspect <= aspect_ratio <= max_aspect):
            filtered_bboxes.append(bbox)

    print(f"Filtered down to {len(filtered_bboxes)} character candidate regions.")

    # 5. Group individual characters into text blocks/lines
    # Create a binary mask representing character locations
    mask = np.zeros(gray.shape, dtype=np.uint8)
    for x, y, w, h in filtered_bboxes:
        # Fill the bounding box on the mask
        cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)

    # Apply morphological closing/dilation to group nearby boxes
    # Using a rectangular kernel where width is larger than height to group horizontally
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, morph_kernel_size)
    grouped_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # Further dilate slightly to ensure solid blocks
    grouped_mask = cv2.dilate(grouped_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    # 6. Find contours of the grouped blocks
    contours, _ = cv2.findContours(grouped_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 7. Draw the final detected blocks on a copy of the original image
    output_img = img.copy()
    detected_blocks_count = 0

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        
        # Filter final text blocks to avoid tiny noise
        if w > filter_params.get('block_min_w', 10) and h > filter_params.get('block_min_h', 10):
            # Draw a green rectangle around the text block
            cv2.rectangle(output_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
            detected_blocks_count += 1

    # Save the output image
    cv2.imwrite(output_path, output_img)
    print(f"Successfully detected {detected_blocks_count} text blocks.")
    print(f"Result saved to: {output_path}")
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MSER Text Block Detection")
    parser.add_argument("--input", type=str, default="text.jpg", help="Path to input image")
    parser.add_argument("--output", type=str, default="detected_text.jpg", help="Path to output image")
    parser.add_argument("--delta", type=int, default=5, help="MSER delta parameter")
    parser.add_argument("--min-area", type=int, default=30, help="MSER minimum area")
    parser.add_argument("--max-area", type=int, default=15000, help="MSER maximum area")
    parser.add_argument("--max-variation", type=float, default=0.25, help="MSER maximum variation")
    parser.add_argument("--kernel-w", type=int, default=25, help="Morphology kernel width for horizontal grouping")
    parser.add_argument("--kernel-h", type=int, default=6, help="Morphology kernel height for vertical grouping")
    
    args = parser.parse_args()

    mser_params = {
        'delta': args.delta,
        'min_area': args.min_area,
        'max_area': args.max_area,
        'max_variation': args.max_variation
    }

    morph_kernel_size = (args.kernel_w, args.kernel_h)

    filter_params = {
        'min_w': 2,
        'max_w': 100,
        'min_h': 5,
        'max_h': 100,
        'min_aspect': 0.1,
        'max_aspect': 3.0,
        'block_min_w': 15,
        'block_min_h': 10
    }

    success = detect_text_blocks(
        image_path=args.input,
        output_path=args.output,
        mser_params=mser_params,
        morph_kernel_size=morph_kernel_size,
        filter_params=filter_params
    )
    
    if success:
        print("Done!")
    else:
        print("Failed to run text block detection.")
