# MSER Text Block Detection

This project implements text block detection in images containing printed text using the **MSER (Maximally Stable Extremal Regions)** algorithm. The solution is developed in Python using the OpenCV library.

## Table of Contents
- [Overview](#overview)
- [How it Works](#how-it-works)
- [Installation](#installation)
- [Usage](#usage)
- [Arguments](#arguments)
- [Example Output](#example-output)

---

## Overview

Text block detection is a fundamental preprocessing step in Optical Character Recognition (OCR) and layout analysis. This tool detects printed text components in an input image, groups them horizontally and vertically based on spatial proximity, and outputs the image with highlighted text blocks (bounding boxes).

---

## How it Works

The pipeline consists of the following steps:

1. **Grayscale Conversion**: The input image is converted to grayscale to simplify region detection.
2. **MSER Detection**: The Maximally Stable Extremal Regions (MSER) algorithm detects stable, connected components (potential letters/characters) in the image based on intensity thresholds.
3. **Filtering Candidates**: The detected regions are filtered by:
   - Width and height (to exclude tiny noise and extremely large objects).
   - Aspect ratio (width / height) to match typical character/word proportions.
4. **Morphological Grouping**:
   - The remaining character regions are drawn onto a blank binary mask.
   - Morphological closing and dilation are applied using a rectangular kernel (larger width than height) to merge horizontally adjacent characters/words into continuous text blocks.
5. **Contour Extraction**: Bounding boxes are computed for the contours of these grouped regions to outline the final text blocks.

---

## Installation

Ensure you have Python 3.8+ installed. You can install the required dependencies using `pip`:

```bash
pip install -r requirements.txt
```

---

## Usage

To run the text block detection script on the default image (`text.jpg`), execute:

```bash
python detect_text.py
```

This will run the detection and save the annotated image as `detected_text.jpg`.

You can also specify custom inputs, outputs, and parameters:

```bash
python detect_text.py --input path/to/your/image.jpg --output path/to/output.jpg --kernel-w 30 --kernel-h 8
```

---

## Arguments

The script supports the following command-line arguments to fine-tune the detection and grouping behavior:

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--input` | `str` | `text.jpg` | Path to the input image. |
| `--output` | `str` | `detected_text.jpg` | Path to save the annotated output image. |
| `--delta` | `int` | `5` | MSER parameter comparing pixel size variations between threshold levels. |
| `--min-area` | `int` | `30` | MSER parameter pruning regions with area smaller than this (in pixels). |
| `--max-area` | `int` | `15000` | MSER parameter pruning regions with area larger than this (in pixels). |
| `--max-variation` | `float` | `0.25` | MSER parameter pruning regions with variation larger than this value. |
| `--kernel-w` | `int` | `25` | Width of the rectangular kernel for horizontal character grouping. |
| `--kernel-h` | `int` | `6` | Height of the rectangular kernel for vertical character grouping. |

---

## Example Output

The output image `detected_text.jpg` will contain green bounding boxes highlighting the detected text blocks, representing either individual sentences, paragraphs, or blocks depending on your morphology kernel settings.
