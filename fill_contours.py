#!/usr/bin/env python3
"""
fill_contours.py – fill the black space of a B&W image with concentric
contour rings that follow the shape of the white objects.

Ring pattern (measured from the nearest white-object edge):
  • <space> px gap  → stays black
  • <thickness> px ring → drawn white
  • <space> px gap  → stays black
  • <thickness> px ring → drawn white
  • …

Usage
-----
    python fill_contours.py input.png [output.png] [--space N] [--thickness N]

If output path is omitted the result is saved next to the input as
<name>_filled.<ext>.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def fill_contours(input_path: str, output_path: str, space: float = 1.0, thickness: float = 1.0, threshold: int = 128, offset_mm: float = 0.0, dpi: float = 96.0, crop: bool = True, invert: bool = False, fill_background: bool = False) -> None:
    """
    Load *input_path*, fill its black areas with contour rings, save to
    *output_path*.

    Parameters
    ----------
    space     : gap in pixels between each ring (and from the white edge to the first ring).
    thickness : width in pixels of each drawn ring.
    threshold : grayscale threshold for binarization (0-255); pixels >= threshold become white.
    offset_mm : additional offset in mm from the contour edge to the first ring (converted via dpi).
    dpi       : image resolution in dots per inch, used to convert offset_mm to pixels.
    crop      : if True, crop the output to the bounding box of all black pixels.
    invert          : if True, invert the binary image before processing (swap black/white roles).
    fill_background : if True, also fill the outermost background black region (default: False).
    """
    # Load as colour first so any coloured input is supported, then convert to grayscale.
    img_color = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if img_color is None:
        raise FileNotFoundError(f"Cannot load image: {input_path}")
    img = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

    # Binarize using the caller-supplied threshold: pixels >= threshold → white, else black.
    _, binary = cv2.threshold(img, threshold - 1, 255, cv2.THRESH_BINARY)

    if invert:
        binary = cv2.bitwise_not(binary)

    # Distance transform on the black area:
    #   distanceTransform(src) gives each non-zero pixel its L2 distance to
    #   the nearest zero pixel.  We invert so that black pixels become 255
    #   and white pixels become 0 → the transform then gives every
    #   originally-black pixel its distance to the nearest white pixel.
    black_mask = cv2.bitwise_not(binary)

    # Identify the outermost background: black connected components that touch the image border.

    if not fill_background:
        num_labels, labels = cv2.connectedComponents(black_mask)
        border_labels = set()
        border_labels.update(np.unique(labels[0, :]).tolist())
        border_labels.update(np.unique(labels[-1, :]).tolist())
        border_labels.update(np.unique(labels[:, 0]).tolist())
        border_labels.update(np.unique(labels[:, -1]).tolist())
        border_labels.discard(0)  # 0 = white pixels in connectedComponents labelling
        background_mask = np.isin(labels, list(border_labels))
    else:
        background_mask = None

    dist = cv2.distanceTransform(black_mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

    # First ring starts at distance `space` + offset_mm (converted to pixels) from the white edge.
    # Each ring has width `thickness`, followed by another gap of `space`.
    output = binary.copy()  # preserve original white objects

    offset_px = offset_mm * dpi / 25.4
    total_rings = 0
    d = space + offset_px
    while True:
        ring_mask = (dist >= d) & (dist < d + thickness)
        if background_mask is not None:
            ring_mask &= ~background_mask

        if not np.any(ring_mask):
            break
        output[ring_mask] = 255
        total_rings += 1
        d += thickness + space

    # Crop to the bounding box of all black pixels so no black border remains.
    if crop:
        black = output == 0
        rows = np.any(black, axis=1)
        cols = np.any(black, axis=0)
        if rows.any():
            rmin, rmax = np.where(rows)[0][[0, -1]]
            cmin, cmax = np.where(cols)[0][[0, -1]]
            output = output[rmin:rmax + 1, cmin:cmax + 1]

    cv2.imwrite(output_path, output)
    print(f"  Threshold   : {threshold}")
    print(f"  Offset      : {offset_mm} mm ({offset_px:.1f} px at {dpi} DPI)")
    print(f"  Space       : {space} px")
    print(f"  Thickness   : {thickness} px")
    print(f"  Rings drawn : {total_rings}")
    print(f"  Output      : {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _default_output(input_path: str) -> str:
    base, ext = os.path.splitext(input_path)
    return f"{base}_filled{ext}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill black areas of a B&W image with contour rings.")
    parser.add_argument("input", help="Input image path")
    parser.add_argument("output", nargs="?", help="Output image path (default: <name>_filled.<ext>)")
    parser.add_argument("--space", type=float, default=1.0, metavar="N",
                        help="Gap in pixels between rings (default: 1)")
    parser.add_argument("--thickness", type=float, default=1.0, metavar="N",
                        help="Width in pixels of each ring (default: 1)")
    parser.add_argument("--threshold", type=int, default=128, metavar="T",
                        help="Grayscale binarization threshold 0-255; pixels >= T become white (default: 128)")
    parser.add_argument("--offset", type=float, default=0.0, metavar="MM",
                        help="Offset in mm from the contour edge to the first ring (default: 0)")
    parser.add_argument("--dpi", type=float, default=300.0, metavar="DPI",
                        help="Image resolution in dots per inch, used to convert --offset to pixels (default: 300)")
    parser.add_argument("--no-crop", action="store_true",
                        help="Disable cropping to the bounding box of black pixels")
    parser.add_argument("--invert", action="store_true",
                        help="Invert the binary image before processing (swap black/white roles)")
    parser.add_argument("--fill-background", action="store_true",
                        help="Also fill the outermost background black region (default: skip it)")
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output or _default_output(input_path)

    if not os.path.isfile(input_path):
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    print(f"  Input       : {input_path}")
    fill_contours(input_path, output_path, space=args.space, thickness=args.thickness, threshold=args.threshold, offset_mm=args.offset, dpi=args.dpi, crop=not args.no_crop, invert=args.invert, fill_background=args.fill_background)


if __name__ == "__main__":
    main()
