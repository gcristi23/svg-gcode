"""
G-code generation from extracted contours.

Strategies
----------
* **Profile cut** – trace the outside / inside of every contour.
* **Pocket clear** – raster-fill the interior of each white region so the
  entire area is carved out to the specified depth.

Both strategies respect:
- work-piece dimensions (width, height in mm)
- cutting depth & step-down per pass
- feed rate (XY), plunge rate (Z)
- safe-Z / retract height
- tool diameter (for offset & step-over)
- spindle speed (optional)
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .image_processor import Contour, ImageData


class GenerationCancelled(Exception):
    """Raised when the user cancels G-code generation."""


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass
class GCodeSettings:
    """All CNC parameters needed for G-code generation."""
    # Work-piece dimensions (mm)
    work_width: float = 29.0
    work_height: float = 29.0

    # Depth
    cut_depth: float = 0.06       # total depth (positive = into material)
    step_down: float = 0.06       # depth per pass

    # Tool
    tool_diameter: float = 0.1  # 1/8" end-mill default
    step_over: float = 0.5       # fraction of tool diameter for pocket passes

    # Speeds
    feed_rate: float = 200.0     # mm/min  XY cutting
    plunge_rate: float = 300.0   # mm/min  Z plunge
    spindle_speed: int = 12000   # RPM  (0 = omit M3/M5)

    # Heights
    safe_z: float = 1.5          # retract height
    travel_z: float = 1.5        # rapid travel height (above work surface)

    # Strategy
    pocket: bool = False          # True = pocket clearing, False = profile only
    pocket_spiral: bool = False   # True = contour-parallel spiral, False = raster
    outside_only: bool = False    # True = skip inner contours (holes/children)

    # Orientation
    rotation_angle: float = 0.0  # degrees CCW (applied after scaling)

    # Tabs (holding bridges for through-cuts – profile passes only)
    tab_count: int = 0        # number of tabs; 0 = disabled
    tab_width: float = 3.0    # width of each tab along the contour (mm)
    tab_height: float = 0.5   # how much material the tab leaves above cut depth (mm)

    # Contour offset – extra outward clearance from the detected contour edge
    # to the actual cut path (mm).  Positive = expand outward; negative = cut inside.
    contour_offset: float = 0.0

    # Thin-line single-side optimisation
    # When enabled, contours whose narrowest bounding-box dimension (in source
    # pixels) is below `thin_line_threshold` are cut with a single spine pass
    # along their centreline rather than tracing the full closed outline.
    thin_line_single_side: bool = True
    thin_line_threshold: float = 30.0   # pixels

    # Post-processor niceties
    units_mm: bool = True        # G21 (mm) vs G20 (inches)
    coolant: bool = False        # M8/M9


# ---------------------------------------------------------------------------
# G-code builder
# ---------------------------------------------------------------------------

class _GCodeBuilder:
    """Low-level helper that accumulates G-code lines."""

    def __init__(self, settings: GCodeSettings):
        self.s = settings
        self.lines: List[str] = []
        self._x: Optional[float] = None
        self._y: Optional[float] = None
        self._z: Optional[float] = None

    # -- Helpers ----------------------------------------------------------

    def _fmt(self, v: float, decimals: int = 3) -> str:
        return f"{v:.{decimals}f}"

    def comment(self, text: str):
        self.lines.append(f"({text})")

    def blank(self):
        self.lines.append("")

    # -- Motion -----------------------------------------------------------

    def rapid(self, x: Optional[float] = None, y: Optional[float] = None,
              z: Optional[float] = None):
        parts = ["G0"]
        if x is not None:
            parts.append(f"X{self._fmt(x)}")
            self._x = x
        if y is not None:
            parts.append(f"Y{self._fmt(y)}")
            self._y = y
        if z is not None:
            parts.append(f"Z{self._fmt(z)}")
            self._z = z
        self.lines.append(" ".join(parts))

    def linear(self, x: Optional[float] = None, y: Optional[float] = None,
               z: Optional[float] = None, f: Optional[float] = None):
        parts = ["G1"]
        if x is not None:
            parts.append(f"X{self._fmt(x)}")
            self._x = x
        if y is not None:
            parts.append(f"Y{self._fmt(y)}")
            self._y = y
        if z is not None:
            parts.append(f"Z{self._fmt(z)}")
            self._z = z
        if f is not None:
            parts.append(f"F{self._fmt(f, 0)}")
        self.lines.append(" ".join(parts))

    def retract(self):
        self.rapid(z=self.s.safe_z)

    def plunge(self, z: float):
        self.linear(z=z, f=self.s.plunge_rate)

    # -- Preamble / Postamble --------------------------------------------

    def preamble(self):
        self.comment("Generated by SVG-GCode Converter")
        self.comment(f"Work size: {self.s.work_width} x {self.s.work_height} mm")
        self.comment(f"Depth: {self.s.cut_depth} mm, step-down: {self.s.step_down} mm")
        self.comment(f"Tool diameter: {self.s.tool_diameter} mm")
        self.comment(f"Feed: {self.s.feed_rate} mm/min, Plunge: {self.s.plunge_rate} mm/min")
        if self.s.rotation_angle != 0.0:
            self.comment(f"Rotation: {self.s.rotation_angle} deg CCW")
        self.blank()
        self.lines.append("G21" if self.s.units_mm else "G20")
        self.lines.append("G90")   # absolute positioning
        self.lines.append("G17")   # XY plane
        if self.s.spindle_speed > 0:
            self.lines.append(f"M3 S{self.s.spindle_speed}")
        if self.s.coolant:
            self.lines.append("M8")
        self.retract()
        self.blank()

    def postamble(self):
        self.blank()
        self.retract()
        self.rapid(x=0, y=0)
        if self.s.coolant:
            self.lines.append("M9")
        if self.s.spindle_speed > 0:
            self.lines.append("M5")
        self.lines.append("M30")

    def build(self) -> str:
        return "\n".join(self.lines) + "\n"


# ---------------------------------------------------------------------------
# Toolpath generation
# ---------------------------------------------------------------------------

def _scale_contour(contour: Contour, w: float, h: float) -> np.ndarray:
    """Scale normalised contour points to mm coordinates, centred at (0, 0)."""
    pts = contour.points.copy()
    pts[:, 0] = pts[:, 0] * w - w / 2
    pts[:, 1] = pts[:, 1] * h - h / 2
    return pts


def _rotate_points(pts: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate *pts* by *angle_deg* degrees counter-clockwise around the origin."""
    if angle_deg == 0.0:
        return pts
    angle_rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    return pts @ rot.T


def _offset_polygon(pts: np.ndarray, offset: float, miter_limit: float = 2.0) -> np.ndarray:
    """
    Offset a polygon by *offset* mm.

    Each vertex is placed at the intersection of the two adjacent
    parallel-offset edge lines (miter join).  When the miter spike exceeds
    *miter_limit* × |offset| (very sharp convex corner), a bevel join is used
    instead.  After all vertices are computed, self-intersecting loops that
    arise at concave portions of the shape are removed.
    """
    if len(pts) < 3:
        return pts

    n = len(pts)
    result: List[np.ndarray] = []

    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]

        e_in  = p_curr - p_prev
        e_out = p_next - p_curr
        len_in  = math.hypot(float(e_in[0]),  float(e_in[1]))
        len_out = math.hypot(float(e_out[0]), float(e_out[1]))

        if len_in < 1e-9 or len_out < 1e-9:
            result.append(p_curr.copy())
            continue

        e_in  = e_in  / len_in
        e_out = e_out / len_out

        # Outward normal for each edge: CW rotation [ey, -ex] (correct for
        # the CCW winding that comes out of _scale_contour / image_processor)
        n_in  = np.array([ float(e_in[1]),  -float(e_in[0])])
        n_out = np.array([float(e_out[1]), -float(e_out[0])])

        # Miter direction: bisector of the two outward normals
        miter = n_in + n_out
        miter_sq = float(miter[0]) ** 2 + float(miter[1]) ** 2

        if miter_sq < 1e-9:
            # 180° reversal – just offset along the incoming normal
            result.append(p_curr + n_in * offset)
            continue

        miter_unit = miter / math.sqrt(miter_sq)
        cos_half = float(miter_unit[0] * n_in[0] + miter_unit[1] * n_in[1])

        if abs(cos_half) < 1e-9:
            # Normals are perpendicular (90° corner pointing wrong way) – bevel
            result.append(p_curr + n_in  * offset)
            result.append(p_curr + n_out * offset)
            continue

        miter_scale = offset / cos_half

        if abs(miter_scale) > miter_limit * abs(offset):
            # Very sharp convex corner – bevel to avoid long spike
            result.append(p_curr + n_in  * offset)
            result.append(p_curr + n_out * offset)
        else:
            result.append(p_curr + miter_unit * miter_scale)

    if len(result) < 3:
        return pts

    out = np.array(result, dtype=float)
    return _remove_self_intersections(out)


def _seg_intersect_point(
    a: np.ndarray, b: np.ndarray,
    c: np.ndarray, d: np.ndarray,
) -> Optional[np.ndarray]:
    """Return the intersection point of segment AB and segment CD, or None."""
    ab = b - a
    cd = d - c
    denom = float(ab[0]) * float(cd[1]) - float(ab[1]) * float(cd[0])
    if abs(denom) < 1e-12:
        return None
    ac = c - a
    t = (float(ac[0]) * float(cd[1]) - float(ac[1]) * float(cd[0])) / denom
    u = (float(ac[0]) * float(ab[1]) - float(ac[1]) * float(ab[0])) / denom
    if 0.0 < t < 1.0 and 0.0 < u < 1.0:
        return a + t * ab
    return None


def _remove_self_intersections(pts: np.ndarray) -> np.ndarray:
    """
    Remove self-intersecting loops from a polygon.

    When two non-adjacent edges cross (which happens at concave sections of an
    outward-expanded polygon), the loop between them is spliced out and
    replaced with the single intersection point.  Repeats until the polygon
    has no more crossings.
    """
    pts_list = [pts[i] for i in range(len(pts))]

    for _ in range(len(pts_list)):          # at most O(n) passes
        n = len(pts_list)
        if n < 4:
            break
        found = False
        for i in range(n):
            a = pts_list[i]
            b = pts_list[(i + 1) % n]
            j_end = n - 1 if i == 0 else n  # avoid checking the wrap edge twice
            for j in range(i + 2, j_end):
                c = pts_list[j]
                d = pts_list[(j + 1) % n]
                pt = _seg_intersect_point(a, b, c, d)
                if pt is not None:
                    # Splice out the loop: keep indices 0..i, then the
                    # intersection, then indices j+1..n-1
                    pts_list = pts_list[:i + 1] + [pt] + pts_list[j + 1:]
                    found = True
                    break
            if found:
                break
        if not found:
            break

    return np.array(pts_list, dtype=float) if len(pts_list) >= 3 else pts


def _segments_intersect(
    a: np.ndarray, b: np.ndarray,
    c: np.ndarray, d: np.ndarray,
) -> bool:
    """Return True if segment AB and segment CD properly intersect."""
    def cross2d(u, v):
        return float(u[0]) * float(v[1]) - float(u[1]) * float(v[0])

    ab = b - a
    cd = d - c
    denom = cross2d(ab, cd)
    if abs(denom) < 1e-12:
        return False  # parallel
    ac = c - a
    t = cross2d(ac, cd) / denom
    u = cross2d(ac, ab) / denom
    return 0.0 < t < 1.0 and 0.0 < u < 1.0


def _point_in_polygon(pt: np.ndarray, poly: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test."""
    x, y = float(pt[0]), float(pt[1])
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _stitch_crosses_hole(
    a: np.ndarray, b: np.ndarray,
    holes: List[np.ndarray],
) -> bool:
    """Return True if the straight move from *a* to *b* cuts through any hole polygon."""
    for hole in holes:
        n = len(hole)
        if n < 3:
            continue
        # Check if the stitch segment intersects any hole edge
        for i in range(n):
            c = hole[i]
            d = hole[(i + 1) % n]
            if _segments_intersect(a, b, c, d):
                return True
        # Check if the midpoint of the stitch is *inside* the hole
        mid = (a + b) / 2
        if _point_in_polygon(mid, hole):
            return True
    return False


def _scanline_intersections(pts: np.ndarray, y: float) -> List[float]:
    """Return sorted X coordinates where a horizontal scan-line at *y* crosses *pts*."""
    intersections: List[float] = []
    n = len(pts)
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        if (p0[1] <= y < p1[1]) or (p1[1] <= y < p0[1]):
            t = (y - p0[1]) / (p1[1] - p0[1])
            intersections.append(p0[0] + t * (p1[0] - p0[0]))
    intersections.sort()
    return intersections


def _subtract_intervals(
    outer: List[List[float]], holes: List[List[float]]
) -> List[List[float]]:
    """Subtract hole intervals from outer fill intervals."""
    result = list(outer)
    for h0, h1 in holes:
        next_result: List[List[float]] = []
        for r0, r1 in result:
            if h1 <= r0 or h0 >= r1:
                next_result.append([r0, r1])
            elif h0 <= r0 and h1 >= r1:
                pass                          # fully consumed
            elif h0 <= r0:
                next_result.append([h1, r1])
            elif h1 >= r1:
                next_result.append([r0, h0])
            else:
                next_result.append([r0, h0])
                next_result.append([h1, r1])
        result = next_result
    return result


def _polygon_signed_area(pts: np.ndarray) -> float:
    """Shoelace formula (vectorised) – positive means CCW winding."""
    x = pts[:, 0]
    y = pts[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y)) / 2.0


def _decimate_polygon(pts: np.ndarray, min_dist: float) -> np.ndarray:
    """
    Remove consecutive vertices that are closer than *min_dist* to the last
    kept vertex.  O(n); keeps the polygon shape while capping point density.
    """
    if len(pts) < 3:
        return pts
    min_dist_sq = min_dist * min_dist
    indices = [0]
    ref = pts[0]
    for i in range(1, len(pts)):
        d = pts[i] - ref
        if d[0] * d[0] + d[1] * d[1] >= min_dist_sq:
            indices.append(i)
            ref = pts[i]
    if len(indices) < 3:
        return pts
    return pts[np.array(indices, dtype=int)]


def _spiral_rings_gen(
    pts: np.ndarray,
    step_over: float,
    cancel_event: Optional[threading.Event] = None,
    max_rings: Optional[int] = None,
):
    """
    Generator that yields successive inward-offset rings, outermost-first.
    Computes one ring at a time so no large list is ever materialised.
    Raises GenerationCancelled if *cancel_event* becomes set.
    Stops early when *max_rings* is reached (useful for preview).
    """
    current = pts.copy()
    min_area = step_over * step_over
    count = 0
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise GenerationCancelled()
        if len(current) < 3:
            break
        if abs(_polygon_signed_area(current)) < min_area:
            break
        if max_rings is not None and count >= max_rings:
            break
        yield current
        current = _offset_polygon(current, -step_over)
        count += 1


def _spiral_rings(
    pts: np.ndarray,
    step_over: float,
    cancel_event: Optional[threading.Event] = None,
) -> List[np.ndarray]:
    """Materialise all rings into a list (kept for preview use)."""
    return list(_spiral_rings_gen(pts, step_over, cancel_event))


def _raster_fill(
    pts: np.ndarray,
    step_over: float,
    holes: Optional[List[np.ndarray]] = None,
) -> List[np.ndarray]:
    """
    Horizontal raster lines filling *pts*, excluding *holes*.
    Returns line-segment arrays, each shape (2, 2).
    """
    if len(pts) < 3:
        return []

    ymin, ymax = pts[:, 1].min(), pts[:, 1].max()
    lines: List[np.ndarray] = []
    y = ymin + step_over / 2

    while y < ymax:
        outer_xs = _scanline_intersections(pts, y)
        intervals: List[List[float]] = [
            [outer_xs[j], outer_xs[j + 1]]
            for j in range(0, len(outer_xs) - 1, 2)
        ]

        if holes:
            for hole_pts in holes:
                hole_xs = _scanline_intersections(hole_pts, y)
                hole_ivs = [
                    [hole_xs[j], hole_xs[j + 1]]
                    for j in range(0, len(hole_xs) - 1, 2)
                ]
                if hole_ivs:
                    intervals = _subtract_intervals(intervals, hole_ivs)

        for x0, x1 in intervals:
            lines.append(np.array([[x0, y], [x1, y]]))

        y += step_over

    return lines


def _is_thin_contour(
    contour: Contour,
    src_width: int,
    src_height: int,
    threshold_px: float,
) -> bool:
    """Return True if *contour* is a thin, elongated shape (like a line) that
    should be cut as a single centreline pass rather than a closed outline.

    Requires both a narrow bounding-box dimension *and* an elongated aspect
    ratio, so small but round/compact shapes (e.g. small circles) — whose
    bounding box can also be under *threshold_px* — are excluded and still
    get their full outline traced instead of being collapsed to a spine.
    """
    pts = contour.points  # normalised [0, 1]
    w_px = (pts[:, 0].max() - pts[:, 0].min()) * src_width
    h_px = (pts[:, 1].max() - pts[:, 1].min()) * src_height
    min_dim = min(w_px, h_px)
    max_dim = max(w_px, h_px)
    if min_dim >= threshold_px:
        return False
    aspect = max_dim / min_dim if min_dim > 1e-9 else float("inf")
    return aspect >= 3.0


def _thin_line_spine(pts: np.ndarray) -> np.ndarray:
    """Approximate the centreline of a thin closed polygon.

    Splits the polygon into its two long halves, reverses the second half so
    the vertices correspond spatially, then returns their point-wise average.
    Works well after Douglas-Peucker simplification (few vertices per edge).
    """
    n = len(pts)
    half = n // 2
    if half < 1:
        return pts
    first = pts[:half]
    second = pts[half: half * 2][::-1]  # reverse so directions match
    return (first + second) / 2.0


def _profile_spine(
    g: _GCodeBuilder,
    pts: np.ndarray,
    z: float,
    s: GCodeSettings,
):
    """Cut a single open pass along *pts* (no return path, no loop close)."""
    if len(pts) < 2:
        return
    g.comment("Profile (single-side – thin line)")
    g.retract()
    g.rapid(x=float(pts[0, 0]), y=float(pts[0, 1]))
    g.plunge(z)
    for pt in pts[1:]:
        g.linear(x=float(pt[0]), y=float(pt[1]), f=s.feed_rate)
    g.retract()


def generate_gcode(
    image_data: ImageData,
    settings: GCodeSettings,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """
    Generate complete G-code from processed image data.

    Parameters
    ----------
    image_data : ImageData
        Output of ``load_and_process``.
    settings : GCodeSettings
        CNC parameters.

    Returns
    -------
    str
        The full G-code program.
    """
    g = _GCodeBuilder(settings)
    g.preamble()

    w = settings.work_width
    h = settings.work_height
    r = settings.tool_diameter / 2
    step_over_mm = settings.tool_diameter * settings.step_over

    # Depth passes
    passes: List[float] = []
    depth = 0.0
    while depth < settings.cut_depth:
        depth = min(depth + settings.step_down, settings.cut_depth)
        passes.append(-depth)  # negative Z = into material

    # "Outside Only" means: cut just the single outermost object's outline,
    # not every top-level object's outline (e.g. skip separate inner shapes).
    if settings.outside_only:
        top_level = [c for c in image_data.contours if not c.is_hole]
        contours_to_cut = [max(top_level, key=lambda c: abs(_polygon_signed_area(c.points)))] if top_level else []
    else:
        contours_to_cut = image_data.contours

    for pass_idx, z_depth in enumerate(passes):
        g.comment(f"--- Pass {pass_idx + 1} at Z={z_depth:.3f} ---")
        g.blank()

        for c_idx, contour in enumerate(contours_to_cut):
            if cancel_event is not None and cancel_event.is_set():
                raise GenerationCancelled()
            if contour.is_hole:
                continue  # holes handled as children

            pts = _rotate_points(_scale_contour(contour, w, h), settings.rotation_angle)
            if settings.contour_offset != 0.0:
                pts = _offset_polygon(pts, settings.contour_offset)

            if settings.pocket:
                _pocket_contour(g, pts, contour, z_depth, settings, w, h,
                                cancel_event=cancel_event)
            else:
                if (settings.thin_line_single_side
                        and _is_thin_contour(contour,
                                             image_data.src_width,
                                             image_data.src_height,
                                             settings.thin_line_threshold)):
                    _profile_spine(g, _thin_line_spine(pts), z_depth, settings)
                else:
                    _profile_contour(g, pts, z_depth, settings)

            # Process children (holes) — profile them to clean up edges
            if not settings.outside_only:
                for child in contour.children:
                    child_pts = _rotate_points(_scale_contour(child, w, h), settings.rotation_angle)
                    if settings.contour_offset != 0.0:
                        child_pts = _offset_polygon(child_pts, -settings.contour_offset)
                    if settings.pocket:
                        # In pocket mode the tool must stay in the white area.
                        # Hole contours have CW winding; _offset_polygon with a
                        # negative offset expands them outward by the tool radius
                        # so the tool centre cleans up the hole edge without
                        # cutting into the black region.
                        child_pts = _offset_polygon(child_pts, -(settings.tool_diameter / 2))
                    if (settings.thin_line_single_side
                            and _is_thin_contour(child,
                                                 image_data.src_width,
                                                 image_data.src_height,
                                                 settings.thin_line_threshold)):
                        _profile_spine(g, _thin_line_spine(child_pts), z_depth, settings)
                    else:
                        _profile_contour(g, child_pts, z_depth, settings)

    g.postamble()
    return g.build()


def _profile_contour(
    g: _GCodeBuilder,
    pts: np.ndarray,
    z: float,
    s: GCodeSettings,
    apply_tabs: bool = True,
):
    """Trace the outline of a contour at depth *z*.

    When *apply_tabs* is True and ``s.tab_count > 0`` the tool is lifted to
    ``z + s.tab_height`` (clamped to Z=0) at each equally-spaced tab zone so
    the workpiece stays attached to the stock.
    """
    if len(pts) < 2:
        return

    g.comment("Profile contour")
    g.retract()
    g.rapid(x=float(pts[0, 0]), y=float(pts[0, 1]))

    use_tabs = apply_tabs and s.tab_count > 0 and s.tab_width > 0.0
    if not use_tabs:
        g.plunge(z)
        for pt in pts[1:]:
            g.linear(x=float(pt[0]), y=float(pt[1]), f=s.feed_rate)
        g.linear(x=float(pts[0, 0]), y=float(pts[0, 1]), f=s.feed_rate)
        g.retract()
        return

    # ------------------------------------------------------------------
    # Profile with tabs
    # tab_z: the Z the tool rises to inside each tab zone (never above 0)
    tab_z = min(z + s.tab_height, 0.0)

    n = len(pts)
    closed = np.vstack([pts, pts[:1]])           # (n+1, 2) – last == first
    diffs = np.diff(closed, axis=0)              # (n, 2)
    seg_len_arr = np.linalg.norm(diffs, axis=1).astype(float)  # (n,)
    perimeter = float(seg_len_arr.sum())

    if perimeter < 1e-9:
        g.plunge(z)
        g.retract()
        return

    # Clamp tab_half so tabs never overlap each other
    max_half = perimeter / (2.0 * s.tab_count)
    tab_half = min(s.tab_width / 2.0, max_half * 0.9)

    # Build sorted list of (arc_pos, entering_tab) transition events.
    # entering_tab=True → lift to tab_z; False → plunge back to z.
    transitions: List[Tuple[float, bool]] = []
    for i in range(s.tab_count):
        center = perimeter * i / s.tab_count
        t_enter = (center - tab_half) % perimeter
        t_exit  = (center + tab_half) % perimeter
        transitions.append((t_enter, True))
        transitions.append((t_exit,  False))
    transitions.sort()

    # Is arc_pos=0 already inside a tab?  True when a tab straddles the
    # start point (t_enter > t_exit because it wraps around the perimeter).
    def _starts_in_tab() -> bool:
        for i in range(s.tab_count):
            c = perimeter * i / s.tab_count
            te = (c - tab_half) % perimeter
            tx = (c + tab_half) % perimeter
            if te > tx:   # wraps: arc_pos=0 lies inside [te..perimeter] ∪ [0..tx]
                return True
        return False

    current_z = tab_z if _starts_in_tab() else z
    g.plunge(current_z)

    ti = 0      # next unprocessed transition index
    arc = 0.0   # distance walked along contour so far

    for seg_idx in range(n):
        p0 = closed[seg_idx]
        p1 = closed[seg_idx + 1]
        seg_len = seg_len_arr[seg_idx]
        seg_end = arc + seg_len

        # Process every transition that falls strictly inside (arc, seg_end)
        while ti < len(transitions):
            t_pos, entering = transitions[ti]
            if t_pos >= seg_end - 1e-9:
                break
            if t_pos <= arc + 1e-9:
                ti += 1
                continue

            frac = (t_pos - arc) / seg_len if seg_len > 1e-9 else 0.0
            px = float(p0[0] + frac * (p1[0] - p0[0]))
            py = float(p0[1] + frac * (p1[1] - p0[1]))

            # Move to transition point at current Z, then change depth
            g.linear(x=px, y=py, f=s.feed_rate)
            new_z = tab_z if entering else z
            if abs(new_z - current_z) > 1e-9:
                g.linear(z=new_z, f=s.plunge_rate)
                current_z = new_z
            ti += 1

        g.linear(x=float(p1[0]), y=float(p1[1]), f=s.feed_rate)
        arc = seg_end

    g.retract()


def _pocket_contour(
    g: _GCodeBuilder,
    pts: np.ndarray,
    contour: Contour,
    z: float,
    s: GCodeSettings,
    w: float,
    h: float,
    cancel_event: Optional[threading.Event] = None,
):
    """Pocket-fill a contour at depth *z*.  Dispatches to raster or spiral."""
    if s.pocket_spiral:
        _pocket_spiral(g, pts, z, s, cancel_event=cancel_event)
    else:
        _pocket_raster(g, pts, contour, z, s, w, h)


def _pocket_raster(
    g: _GCodeBuilder,
    pts: np.ndarray,
    contour: Contour,
    z: float,
    s: GCodeSettings,
    w: float,
    h: float,
):
    """Raster-fill a contour at depth *z*, skipping black (hole) regions."""
    if len(pts) < 3:
        return

    step_over_mm = s.tool_diameter * s.step_over
    offset = s.tool_diameter / 2

    # Offset polygon inward by tool radius for pocket
    inner = _offset_polygon(pts, -offset)

    # Collect hole polygons (black regions inside white area).
    # Each hole is rotated to match the outer contour's coordinate system and
    # then expanded outward by the tool radius so the tool centre stays fully
    # inside the white (carveable) area and never crosses into the black region.
    # Hole contours have CW winding after the Y-flip in image_processor; for a
    # CW polygon _offset_polygon(-offset) moves vertices outward (expanding the
    # exclusion zone), which is the opposite of what it does for the CCW outer
    # contour.
    hole_polygons: List[np.ndarray] = []
    for child in contour.children:
        child_pts = _rotate_points(_scale_contour(child, w, h), s.rotation_angle)
        child_pts = _offset_polygon(child_pts, -offset)   # expand exclusion zone by tool radius
        hole_polygons.append(child_pts)

    # Raster fill, subtracting holes from each scan-line
    raster_lines = _raster_fill(
        inner, step_over_mm,
        holes=hole_polygons if hole_polygons else None,
    )

    if not raster_lines:
        # Polygon too small for pocket — fall back to a profile pass
        _profile_contour(g, pts, z, s, apply_tabs=False)
        return

    g.comment("Pocket fill")

    # Zigzag: plunge once, stitch lines at cut depth.
    # Only retract when the connector between lines crosses a hole.
    forward = True
    first = True
    prev_end: Optional[np.ndarray] = None
    for line in raster_lines:
        if not forward:
            line = line[::-1]

        line_start = line[0]
        line_end   = line[1]

        if first:
            g.retract()
            g.rapid(x=float(line_start[0]), y=float(line_start[1]))
            g.plunge(z)
            first = False
        else:
            if hole_polygons and _stitch_crosses_hole(prev_end, line_start, hole_polygons):
                g.retract()
                g.rapid(x=float(line_start[0]), y=float(line_start[1]))
                g.plunge(z)
            else:
                g.linear(x=float(line_start[0]), y=float(line_start[1]), f=s.feed_rate)

        g.linear(x=float(line_end[0]), y=float(line_end[1]), f=s.feed_rate)
        prev_end = line_end
        forward = not forward

    g.retract()

    # Finish with a profile pass to clean edges
    _profile_contour(g, pts, z, s, apply_tabs=False)


def _pocket_spiral(
    g: _GCodeBuilder,
    pts: np.ndarray,
    z: float,
    s: GCodeSettings,
    cancel_event: Optional[threading.Event] = None,
):
    """
    Contour-parallel (spiral) pocket fill – fast streaming implementation.

    Rings are computed and emitted one at a time (generator) so no large list
    is ever allocated.  G-code lines are written directly to g.lines via
    list.extend, bypassing the per-point g.linear() overhead.  The F feed
    rate is emitted only on the first XY move after the plunge.
    """
    if len(pts) < 3:
        return

    step_over_mm = s.tool_diameter * s.step_over
    offset = s.tool_diameter / 2

    inner = _offset_polygon(pts, -offset)
    # Cap vertex density: no closer than step_over apart – avoids bloated
    # G-code for high-resolution source contours.
    inner = _decimate_polygon(inner, step_over_mm)

    gen = _spiral_rings_gen(inner, step_over_mm, cancel_event=cancel_event)
    first_ring = next(gen, None)
    if first_ring is None:
        _profile_contour(g, pts, z, s, apply_tabs=False)
        return

    g.comment("Pocket fill (spiral)")
    g.retract()
    g.rapid(x=float(first_ring[0, 0]), y=float(first_ring[0, 1]))
    g.plunge(z)

    lines = g.lines  # local ref – avoids repeated attribute lookup
    feed_tag = f" F{s.feed_rate:.0f}"

    def _emit(ring: np.ndarray, set_feed: bool = False) -> None:
        """Append G-code for *ring*; vertex 0 is already the tool position."""
        xs, ys = ring[:, 0], ring[:, 1]
        n = len(xs)
        if n > 1:
            tag = feed_tag if set_feed else ""
            lines.append(f"G1 X{xs[1]:.3f} Y{ys[1]:.3f}{tag}")
            lines.extend(f"G1 X{xs[i]:.3f} Y{ys[i]:.3f}" for i in range(2, n))
        # close the ring
        lines.append(f"G1 X{xs[0]:.3f} Y{ys[0]:.3f}")

    _emit(first_ring, set_feed=True)

    for ring in gen:
        # Step inward to this ring's start without retracting
        lines.append(f"G1 X{ring[0, 0]:.3f} Y{ring[0, 1]:.3f}")
        _emit(ring)

    g.retract()

    # Finish with a profile pass to clean the outer edge
    _profile_contour(g, pts, z, s, apply_tabs=False)


# ---------------------------------------------------------------------------
# Preview data (for the GUI canvas)
# ---------------------------------------------------------------------------

def get_toolpath_preview(
    image_data: ImageData,
    settings: GCodeSettings,
) -> List[List[Tuple[float, float]]]:
    """
    Return toolpath polylines in mm coordinates for 2-D preview.
    Each polyline is a list of (x, y) tuples.
    """
    w = settings.work_width
    h = settings.work_height
    step_over_mm = settings.tool_diameter * settings.step_over
    offset = settings.tool_diameter / 2

    paths: List[List[Tuple[float, float]]] = []

    # "Outside Only" means: preview just the single outermost object's
    # outline, not every top-level object's outline.
    if settings.outside_only:
        top_level = [c for c in image_data.contours if not c.is_hole]
        contours_to_draw = [max(top_level, key=lambda c: abs(_polygon_signed_area(c.points)))] if top_level else []
    else:
        contours_to_draw = image_data.contours

    for contour in contours_to_draw:
        if contour.is_hole:
            continue

        pts = _rotate_points(_scale_contour(contour, w, h), settings.rotation_angle)
        if settings.contour_offset != 0.0:
            pts = _offset_polygon(pts, settings.contour_offset)

        # Profile
        profile = [(float(p[0]), float(p[1])) for p in pts]
        profile.append(profile[0])  # close
        paths.append(profile)

        if settings.pocket:
            inner = _offset_polygon(pts, -offset)
            inner_dec = _decimate_polygon(inner, step_over_mm)
            if settings.pocket_spiral:
                for ring in _spiral_rings_gen(inner_dec, step_over_mm, max_rings=200):
                    loop = [(float(p[0]), float(p[1])) for p in ring]
                    loop.append(loop[0])
                    paths.append(loop)
            else:
                hole_polygons = [
                    _rotate_points(_scale_contour(child, w, h), settings.rotation_angle)
                    for child in contour.children
                ]
                raster = _raster_fill(
                    inner, step_over_mm,
                    holes=hole_polygons if hole_polygons else None,
                )
                for seg in raster:
                    paths.append([
                        (float(seg[0, 0]), float(seg[0, 1])),
                        (float(seg[1, 0]), float(seg[1, 1])),
                    ])

        if not settings.outside_only:
            for child in contour.children:
                child_pts = _rotate_points(_scale_contour(child, w, h), settings.rotation_angle)
                if settings.contour_offset != 0.0:
                    child_pts = _offset_polygon(child_pts, -settings.contour_offset)
                cp = [(float(p[0]), float(p[1])) for p in child_pts]
                cp.append(cp[0])
                paths.append(cp)

    return paths
