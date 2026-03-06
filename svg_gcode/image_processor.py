"""
Image / SVG loading, thresholding, and contour extraction.

The pipeline:
1. Load an SVG (rasterised via svgpathtools → Pillow) **or** a raster image.
2. Convert to greyscale → apply binary threshold → white = area to carve.
3. Find contours (OpenCV) and return them as lists of (x, y) points
   normalised to [0, 1] × [0, 1] (origin = bottom-left, CNC-style).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image

# Optional SVG support
try:
    import svgpathtools
    _HAS_SVG = True
except ImportError:
    _HAS_SVG = False


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Contour:
    """A single closed contour (polygon) in normalised coordinates."""
    points: np.ndarray          # shape (N, 2), values in [0, 1]
    is_hole: bool = False       # True ➜ this is a hole inside another shape
    children: List["Contour"] = field(default_factory=list)


@dataclass
class ImageData:
    """Result of loading + processing an image."""
    binary: np.ndarray          # uint8, 0 or 255
    contours: List[Contour]
    src_width: int
    src_height: int


# ---------------------------------------------------------------------------
# SVG → raster helper
# ---------------------------------------------------------------------------

def _rasterise_svg(path: str, target_px: int = 2000) -> np.ndarray:
    """Render an SVG file to a greyscale NumPy array via svgpathtools + Pillow."""
    if not _HAS_SVG:
        raise ImportError("svgpathtools is required to load SVG files.  "
                          "Install it with:  pip install svgpathtools")

    paths, attributes, svg_attributes = svgpathtools.svg2paths2(path)

    # Determine SVG viewBox / dimensions
    vb = svg_attributes.get("viewBox", "")
    if vb:
        parts = vb.replace(",", " ").split()
        vb_w, vb_h = float(parts[2]), float(parts[3])
    else:
        # Fallback: bounding box of all paths
        xmin = ymin = float("inf")
        xmax = ymax = float("-inf")
        for p in paths:
            bb = p.bbox()  # xmin, xmax, ymin, ymax
            xmin = min(xmin, bb[0])
            xmax = max(xmax, bb[1])
            ymin = min(ymin, bb[2])
            ymax = max(ymax, bb[3])
        vb_w = xmax - xmin
        vb_h = ymax - ymin

    scale = target_px / max(vb_w, vb_h)
    w = int(vb_w * scale)
    h = int(vb_h * scale)

    # Draw paths onto a white image (filled black where paths are)
    img = np.ones((h, w), dtype=np.uint8) * 255

    for p, attr in zip(paths, attributes):
        pts = []
        num_samples = max(int(p.length() * scale / 2), 20)
        for i in range(num_samples + 1):
            t = i / num_samples
            c = p.point(t)
            x = int((c.real - (float(vb.replace(",", " ").split()[0]) if vb else xmin)) * scale)
            y = int((c.imag - (float(vb.replace(",", " ").split()[1]) if vb else ymin)) * scale)
            pts.append([x, y])
        pts_arr = np.array(pts, dtype=np.int32)

        # Determine fill: default is black unless fill is explicitly white/none
        fill = attr.get("fill", "black").strip().lower()
        if fill in ("none", "transparent"):
            continue
        if fill in ("#fff", "#ffffff", "white", "rgb(255,255,255)"):
            colour = 255
        else:
            colour = 0

        cv2.fillPoly(img, [pts_arr], colour)

    return img


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_and_process(
    filepath: str,
    threshold: int = 128,
    invert: bool = False,
    simplify_epsilon: float = 1.0,
) -> ImageData:
    """
    Load an image or SVG, threshold it, extract contours.

    Parameters
    ----------
    filepath : str
        Path to SVG, PNG, JPG, BMP, or TIFF file.
    threshold : int
        Pixel value (0-255) dividing black from white.
    invert : bool
        If True, invert the image before thresholding (useful if the file
        convention is opposite to what we expect).
    simplify_epsilon : float
        Contour approximation tolerance in **pixels**.  Higher = fewer points.

    Returns
    -------
    ImageData
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".svg":
        grey = _rasterise_svg(filepath)
    else:
        pil_img = Image.open(filepath).convert("L")
        grey = np.array(pil_img)

    if invert:
        grey = 255 - grey

    # Binary threshold: white (255) = area to carve, black (0) = leave alone
    _, binary = cv2.threshold(grey, threshold, 255, cv2.THRESH_BINARY)

    h, w = binary.shape
    contours = _extract_contours(binary, simplify_epsilon)

    return ImageData(
        binary=binary,
        contours=contours,
        src_width=w,
        src_height=h,
    )


# ---------------------------------------------------------------------------
# Contour extraction helpers
# ---------------------------------------------------------------------------

def _extract_contours(
    binary: np.ndarray,
    epsilon: float,
) -> List[Contour]:
    """
    Find contours in a binary image and convert them to normalised Contour
    objects with parent/child (hole) relationships.
    """
    h, w = binary.shape

    # findContours expects white objects on black background to find outer
    # contours.  Our convention: white = carve.  So white regions are the
    # "objects".
    cnts, hierarchy = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return []

    hierarchy = hierarchy[0]  # shape (N, 4): [next, prev, child, parent]

    contour_objs: List[Contour] = []
    index_map: dict[int, Contour] = {}

    for idx, (cnt, hier) in enumerate(zip(cnts, hierarchy)):
        # Approximate polygon
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        pts = approx.reshape(-1, 2).astype(np.float64)

        # Normalise to [0, 1] and flip Y so origin = bottom-left
        pts[:, 0] /= w
        pts[:, 1] = 1.0 - pts[:, 1] / h

        parent_idx = hier[3]
        is_hole = parent_idx != -1

        c = Contour(points=pts, is_hole=is_hole)
        index_map[idx] = c

        if is_hole and parent_idx in index_map:
            index_map[parent_idx].children.append(c)
        else:
            contour_objs.append(c)

    return contour_objs
