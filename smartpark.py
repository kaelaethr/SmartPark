"""
SmartPark: A Computer Vision-Based Parking Space Occupancy Monitoring System
CSC 126 - Computer Vision Midterm Project

What this does:
    Reads a parking-lot image or video from a fixed camera, looks at every
    parking space (defined in spaces.json), and classifies it as
    OCCUPIED or VACANT. Draws a colored overlay and a dashboard (total, occupied,
    vacant, occupancy %).

Laboratory topics used:
    a. Image Operations              -> resize, grayscale, Gaussian/median blur
    b. Image Segmentation            -> adaptive thresholding + morphology
    d. Image Analysis & Transformation -> perspective warp of each space,
                                         pixel-ratio analysis, contour/polygon drawing
    +  Frame stabilization (drone drift) -> ORB feature matching + RANSAC affine transform

Method (per space):
    1. Align the frame back to the first frame (stabilizer), because the drone drifts
    2. Take the space's polygon and warp it (perspective transform) into an upright rectangle
    3. Compute the DETAIL score: gradient energy (Sobel) normalized by brightness.
       A car has detail (windows, roof, edges); asphalt -- even wet and dark --
       is smooth and flat.
    4. If the DETAIL score > DETAIL_T -> OCCUPIED        (default rule)

    The old rule (--rule classic) uses the EDGE ratio + FOREIGN color ratio.
    It is kept for the comparison in the documentation; wet asphalt fools it more easily.

Why DETAIL: in analyze_features.py, only the detail score separated occupied from
vacant without a single error (AUC 1.000) on 286 labeled spaces; the edge and
color features only reached ~85%.

Run:
    python select_spaces.py --source sample_inputs/lot.jpg     (first, define the spaces)
    python smartpark.py --source sample_inputs/lot.jpg --labels labels.json
    python smartpark.py --source sample_inputs/lot.mp4

Controls:
    q / ESC = quit      s = save screenshot     d = show/hide analysis view (has a scroll slider / mouse wheel when there are many spaces)
    e = evaluate (needs --labels)                 SPACE = pause / resume
    - / = = make the display smaller / larger
    l = save labels_draft.json from the current result (for you to correct)
"""

import argparse
import json
import os
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

# ---------------------------------------------------------------
# SETTINGS (tune these for your video/lighting)
# ---------------------------------------------------------------
FRAME_WIDTH = 1440         # width used by select_spaces.py; smartpark.py reads the width from spaces.json
WARP_W, WARP_H = 80, 120   # size of the rectangle a space is warped into
INSET = 0.12               # crop 12% off each side so the white parking lines are left out
BLOCK_SIZE = 25            # adaptive threshold neighborhood (odd)
C_CONST = 16               # subtracted from the mean; higher = fewer edges kept
OCCUPIED_RATIO = 0.12      # EDGE ratio above this = occupied
FOREIGN_RATIO = 0.40       # FOREIGN ratio above this = occupied
DELTA_T = 14               # how far (Lab distance) a color must be from the asphalt to count as "different"
L_WEIGHT = 0.5             # lower weight for brightness (L) so shadows / wet asphalt don't fool it
VACANT_REF_FRACTION = 0.25 # the lowest 25% of EDGE ratios are used as the asphalt reference
LOCAL_REF = True           # True = each space gets its own asphalt reference from its neighbors
NEIGHBORS = 30             # how many nearest spaces are used for the local reference
LOCAL_EMPTY_FRACTION = 0.3 # among the neighbors, the lowest 30% by EDGE ratio are used
RULE = "detail"            # "detail" = use the detail/texture score (default); "classic" = edge + color
DETAIL_T = 0.15            # DETAIL score above this = occupied (from analyze_features.py)
EXTRA_FEATURES = False     # True = also compute the extra features (for analyze_features.py)
CHROMA_T = 6               # how far the chroma (a,b) must be from the asphalt to count as "colored"
STAB_SCALE = 0.5           # image scale used by the stabilizer (0.5 = half size)
REF_SMOOTH = 0.1           # how fast the asphalt reference color updates (0-1)
SMOOTH_FRAMES = 7          # average over the last N frames so it doesn't flicker (video)

ANALYSIS_WINDOW = "Space Analysis"
ANALYSIS_VIEW_H = 800      # visible height of the analysis window (the rest scrolls)

SCREENSHOT_DIR = "outputs"
REPORT_FILE = "evaluation_report.txt"

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")

# Colors (BGR)
GREEN = (0, 200, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
YELLOW_T = (0, 220, 255)
BLACK = (0, 0, 0)


# ---------------------------------------------------------------
# SOURCE HANDLING
# ---------------------------------------------------------------
def screen_size():
    """Get the screen size (width, height). Falls back to 1366x768 if it can't be detected."""
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
    except Exception:
        return 1366, 768


def fit_scale(width, height, override=None):
    """
    How much to shrink the display so it fits the screen (nothing cut off).
    Never upscales (max 1.0) unless --scale overrides it.
    Leaves room for the taskbar and the title bar.
    """
    if override:
        return override
    sw, sh = screen_size()
    return min(1.0, (sw * 0.95) / width, (sh * 0.82) / height)


def to_display(img, scale):
    """Resize a copy for display only. The original (used for screenshots) is unchanged."""
    if abs(scale - 1.0) < 1e-3:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def parse_args():
    parser = argparse.ArgumentParser(description="SmartPark - Parking Occupancy Monitor")
    parser.add_argument("--source", required=True,
                        help="image or video path (or 0 for a webcam)")
    parser.add_argument("--spaces", default="spaces.json",
                        help="JSON file with the parking space polygons")
    parser.add_argument("--threshold", type=float, default=None,
                        help="override OCCUPIED_RATIO (edge) for tuning")
    parser.add_argument("--foreign", type=float, default=None,
                        help="override FOREIGN_RATIO (color) for tuning")
    parser.add_argument("--delta", type=float, default=None,
                        help="override DELTA_T (Lab distance) for tuning")
    parser.add_argument("--vacant-ids", type=int, nargs="+", default=None,
                        help="space IDs you are sure are VACANT (for the asphalt reference)")
    parser.add_argument("--baseline-ids", type=int, nargs="+", default=None,
                        help="space IDs that are VACANT in the first frame but have a marking/stain/shadow; "
                             "their look is saved as a baseline so they don't become false positives")
    parser.add_argument("--speed", type=int, default=1,
                        help="video playback speed: 2 = process every 2nd frame (2x faster)")
    parser.add_argument("--rule", choices=["detail", "classic"], default="detail",
                        help="detail = texture score (default); classic = edge + color (the older method)")
    parser.add_argument("--detail", type=float, default=None,
                        help="override DETAIL_T (the detail score threshold)")
    parser.add_argument("--scale", type=float, default=None,
                        help="display window scale (e.g. 0.7). Default: automatic, to fit the screen")
    parser.add_argument("--analyze-every", type=int, default=3,
                        help="analyze the spaces every N frames (default 3). Higher = smoother video, "
                             "but the red/green overlay updates less often")
    parser.add_argument("--global-ref", action="store_true",
                        help="use one asphalt color for the whole lot (not local)")
    parser.add_argument("--no-stabilize", action="store_true",
                        help="turn off the drone drift correction")
    parser.add_argument("--labels", default=None,
                        help="JSON file with manual labels (for evaluation)")
    return parser.parse_args()


def is_image(source):
    """Is the source an image (by file extension)?"""
    return source.lower().endswith(IMAGE_EXT)


def resize_frame(frame):
    """Image Operation: resize the frame to FRAME_WIDTH (used by every script)."""
    h, w = frame.shape[:2]
    scale = FRAME_WIDTH / w
    return cv2.resize(frame, (FRAME_WIDTH, int(h * scale)))


def read_first_frame(source):
    """Read the first frame from an image/video/webcam. Used by select_spaces.py."""
    if is_image(source):
        frame = cv2.imread(source)
    else:
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            frame = None
    return None if frame is None else resize_frame(frame)


# ---------------------------------------------------------------
# PARKING SPACES
# ---------------------------------------------------------------
def order_points(pts):
    """
    Put the 4 points in order: top-left, top-right, bottom-right, bottom-left.
    This keeps the perspective warp from twisting.
    """
    pts = np.array(pts, dtype="float32")
    s = pts.sum(axis=1)                  # x + y
    d = np.diff(pts, axis=1).ravel()     # y - x
    return np.array([pts[np.argmin(s)],  # top-left = smallest sum
                     pts[np.argmin(d)],  # top-right
                     pts[np.argmax(s)],  # bottom-right
                     pts[np.argmax(d)]], # bottom-left
                    dtype="float32")


def load_spaces(path):
    """
    Read spaces.json.
    Returns (dict {id: 4x2 float32 array}, the frame_width the spaces were clicked at).
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    spaces = {int(sid): order_points(poly) for sid, poly in data["spaces"].items()}
    return spaces, int(data.get("frame_width", FRAME_WIDTH))


# ---------------------------------------------------------------
# a. IMAGE OPERATIONS
# ---------------------------------------------------------------
def to_gray(frame):
    """Grayscale + a small blur to remove noise."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (3, 3), 0)


# ---------------------------------------------------------------
# d. IMAGE ANALYSIS AND TRANSFORMATION  +  b. IMAGE SEGMENTATION
# ---------------------------------------------------------------
_matrix_cache = {}   # {polygon bytes: perspective matrix} -- polygons never change, so each is computed once


def warp_space(img, polygon):
    """
    Perspective transform: turn a tilted parking space into an upright rectangle
    so every space has the same size and is easy to analyze.
    Works on gray, color, or multi-channel (up to 4) images.
    """
    key = polygon.tobytes()
    matrix = _matrix_cache.get(key)
    if matrix is None:
        dst = np.array([[0, 0], [WARP_W - 1, 0],
                        [WARP_W - 1, WARP_H - 1], [0, WARP_H - 1]], dtype="float32")
        matrix = cv2.getPerspectiveTransform(polygon, dst)
        _matrix_cache[key] = matrix
    warped = cv2.warpPerspective(img, matrix, (WARP_W, WARP_H))

    # crop the sides (INSET) so the painted lines are left out
    mx, my = int(WARP_W * INSET), int(WARP_H * INSET)
    return warped[my:WARP_H - my, mx:WARP_W - mx]


def edge_analysis(gray_crop):
    """
    EDGE evidence:
    - median blur (3x3) to clean it up; faster than 5x5
    - adaptive threshold (inverse) -> edges/texture become white
    - morphological close to connect broken edges
    Returns (white_ratio, threshold_image).
    """
    crop = cv2.medianBlur(gray_crop, 3)
    thresh = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, BLOCK_SIZE, C_CONST)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return cv2.countNonZero(thresh) / float(thresh.size), thresh


def estimate_asphalt(lab_crops, edge_ratios, vacant_ids):
    """
    Find the asphalt color (Lab) from spaces that probably have no car.
    - with --vacant-ids, use those
    - otherwise, take the spaces with the lowest EDGE ratio
    Median over all pixels so a little dirt or shadow doesn't affect it.
    """
    ids = [i for i in (vacant_ids or []) if i in lab_crops]
    if not ids:
        # no --vacant-ids (or the given IDs are wrong) -> use the spaces with the fewest edges
        ordered = sorted(edge_ratios, key=edge_ratios.get)
        ids = ordered[:max(3, int(len(ordered) * VACANT_REF_FRACTION))]
    pixels = np.concatenate([lab_crops[i].reshape(-1, 3) for i in ids])
    return np.median(pixels, axis=0).astype(np.float32)


def foreign_analysis(lab_crop, asphalt):
    """
    FOREIGN evidence (segmentation by color):
    Compute each pixel's Lab distance from the asphalt color.
    A far pixel = "different" (part of a car). This works even when a car's roof is
    dark or flat, as long as its color differs from the asphalt.
    asphalt can be one color (3 numbers) or a baseline crop (per pixel) of the same size.
    Returns (foreign_ratio, mask).
    """
    diff = lab_crop.astype(np.float32) - asphalt
    dist = np.sqrt((diff[..., 0] * L_WEIGHT) ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2)
    mask = (dist > DELTA_T).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # remove noise
    return cv2.countNonZero(mask) / float(mask.size), mask


# ---------------------------------------------------------------
# FRAME STABILIZATION (for drone drift)
# ---------------------------------------------------------------
class Stabilizer:
    """
    The drone sways in the wind, so the parking spaces shift in the frame.
    Fix: align every frame back to the first frame (the reference).
    Method: ORB features -> match -> RANSAC estimateAffinePartial2D (shift/rotate/scale) -> warpAffine.
    RANSAC ignores moving cars (outliers).
    """

    def __init__(self, ref_frame):
        self.orb = cv2.ORB_create(1200)    # fewer features + a smaller image = faster matching
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref_kp, self.ref_des = self.orb.detectAndCompute(self._small_gray(ref_frame), None)
        self.last_M = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        self.locked = True

    @staticmethod
    def _small_gray(frame):
        """Grayscale at half size; ORB runs 3x faster and is still accurate enough for drift."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, None, fx=STAB_SCALE, fy=STAB_SCALE, interpolation=cv2.INTER_AREA)

    def align(self, frame):
        """Returns (aligned frame, locked). locked=False when matching failed and the last transform was reused."""
        h, w = frame.shape[:2]
        kp, des = self.orb.detectAndCompute(self._small_gray(frame), None)
        self.locked = False

        if des is not None and self.ref_des is not None:
            matches = sorted(self.matcher.match(des, self.ref_des), key=lambda m: m.distance)[:400]
            if len(matches) >= 20:
                # scale the coordinates back to full size (÷ STAB_SCALE) so the transform fits the full frame
                src = np.float32([kp[m.queryIdx].pt for m in matches]) / STAB_SCALE
                dst = np.float32([self.ref_kp[m.trainIdx].pt for m in matches]) / STAB_SCALE
                M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                         ransacReprojThreshold=3.0)
                # sanity check: enough inliers and no extreme scale change
                if M is not None and inliers.sum() >= 15:
                    scale = float(np.hypot(M[0, 0], M[1, 0]))
                    if 0.9 < scale < 1.1:
                        self.last_M = M
                        self.locked = True

        aligned = cv2.warpAffine(frame, self.last_M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        return aligned, self.locked


# ---------------------------------------------------------------
# OUTPUT: overlays, dashboard, analysis view
# ---------------------------------------------------------------
def draw_spaces(frame, spaces, status):
    """Paint each space's polygon: red = occupied, green = vacant."""
    overlay = frame.copy()
    for sid, poly in spaces.items():
        color = RED if status[sid] else GREEN
        pts = poly.astype(np.int32)
        cv2.fillPoly(overlay, [pts], color)           # fill (made semi-transparent below)
    frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    for sid, poly in spaces.items():
        color = RED if status[sid] else GREEN
        pts = poly.astype(np.int32)
        cv2.polylines(frame, [pts], True, color, 2)   # outline
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(frame, str(sid), (cx - 8, cy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 2)
    return frame


def draw_dashboard(frame, total, occupied, locked=None):
    """Top-left dashboard: total, occupied, vacant, occupancy %."""
    vacant = total - occupied
    percent = (occupied / total * 100) if total else 0.0

    cv2.rectangle(frame, (10, 10), (250, 125), BLACK, -1)
    cv2.rectangle(frame, (10, 10), (250, 125), WHITE, 1)
    lines = [("SMARTPARK", WHITE),
             (f"Total spaces : {total}", WHITE),
             (f"Occupied     : {occupied}", RED),
             (f"Vacant       : {vacant}", GREEN),
             (f"Occupancy    : {percent:.1f}%", WHITE)]
    y = 32
    for text, color in lines:
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        y += 22

    # stabilizer status (for drone video)
    if locked is not None:
        text, color = ("Stabilizer: LOCKED", GREEN) if locked else ("Stabilizer: LOST", RED)
        cv2.putText(frame, text, (12, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return frame


def build_analysis_view(masks, scores, status, cols=10):
    """
    Grid of each space's segmentation (edges OR foreign-color mask).
    Under each tile: d = DETAIL score (used by the default rule), e = EDGE ratio, f = FOREIGN ratio.
    Useful for the demo, tuning, and documentation screenshots.
    """
    tiles = []
    for sid in sorted(masks):
        tile = cv2.cvtColor(masks[sid], cv2.COLOR_GRAY2BGR)
        tile = cv2.resize(tile, (80, 100))
        color = RED if status[sid] else GREEN
        cv2.rectangle(tile, (0, 0), (79, 99), color, 2)
        cv2.putText(tile, f"#{sid}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        e, f, d = scores[sid]
        cv2.putText(tile, f"d{d:.2f}", (4, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.38, YELLOW_T, 1)
        cv2.putText(tile, f"e{e:.2f} f{f:.2f}", (4, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.38, WHITE, 1)
        tiles.append(tile)

    # pad so the last row is complete
    while len(tiles) % cols != 0:
        tiles.append(np.zeros((100, 80, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


# ---------------------------------------------------------------
# EVALUATION (compared with manual labels)
# ---------------------------------------------------------------
def evaluate(status, labels_path, source, frame_no):
    """
    Compare the program's result with the manual labels.
    Positive class = OCCUPIED.
    labels.json format: {"1": "occupied", "2": "vacant", ...}
    """
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = {int(k): v.lower() == "occupied" for k, v in json.load(f).items()}

    tp = tn = fp = fn = 0
    wrong = []
    for sid, truth in labels.items():
        if sid not in status:
            continue
        pred = status[sid]
        if truth and pred:
            tp += 1
        elif not truth and not pred:
            tn += 1
        elif not truth and pred:
            fp += 1
            wrong.append((sid, "vacant", "occupied"))
        else:
            fn += 1
            wrong.append((sid, "occupied", "vacant"))

    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    report = (f"--- Evaluation | {datetime.now():%Y-%m-%d %H:%M:%S} | {source} | frame {frame_no} ---\n"
              f"Spaces evaluated : {total}\n"
              f"TP={tp}  TN={tn}  FP={fp}  FN={fn}\n"
              f"Accuracy  : {accuracy:.2%}\n"
              f"Precision : {precision:.2%}\n"
              f"Recall    : {recall:.2%}\n"
              f"F1-score  : {f1:.2%}\n")
    if wrong:
        report += "Sayop nga spaces (id: tinuod -> predicted): "
        report += ", ".join(f"#{s}: {t} -> {p}" for s, t, p in wrong) + "\n"
    print(report)
    with open(REPORT_FILE, "a", encoding="utf-8") as f:
        f.write(report + "\n")


# ---------------------------------------------------------------
# PIPELINE PER FRAME
# ---------------------------------------------------------------
# scroll state of the Space Analysis window
scroll = {"y": 0, "max": 0, "open": False}


def on_scroll_bar(value):
    """Slider callback: store the new scroll position."""
    scroll["y"] = value


def on_analysis_mouse(event, x, y, flags, param):
    """Mouse-wheel scrolling inside the analysis window."""
    if event == cv2.EVENT_MOUSEWHEEL:
        # the delta is positive when the wheel moves up
        if hasattr(cv2, "getMouseWheelDelta"):
            up = cv2.getMouseWheelDelta(flags) > 0
        else:
            up = flags > 0
        new_y = int(np.clip(scroll["y"] + (-100 if up else 100), 0, scroll["max"]))
        scroll["y"] = new_y
        cv2.setTrackbarPos("scroll", ANALYSIS_WINDOW, new_y)    # keep the slider in sync


def show_analysis(grid):
    """
    Show the analysis grid. If it is very tall (many spaces), only 800 px are visible
    and a slider and the mouse wheel scroll it.
    """
    scroll["max"] = max(0, grid.shape[0] - ANALYSIS_VIEW_H)
    if not scroll["open"]:
        cv2.namedWindow(ANALYSIS_WINDOW)
        if scroll["max"] > 0:
            cv2.createTrackbar("scroll", ANALYSIS_WINDOW, scroll["y"], scroll["max"], on_scroll_bar)
            cv2.setMouseCallback(ANALYSIS_WINDOW, on_analysis_mouse)
        scroll["open"] = True
    y = min(scroll["y"], scroll["max"])
    cv2.imshow(ANALYSIS_WINDOW, grid[y:y + ANALYSIS_VIEW_H])


def close_analysis():
    """Close the analysis window (so the slider is recreated the next time it opens)."""
    cv2.destroyWindow(ANALYSIS_WINDOW)
    scroll["open"] = False


def build_neighbors(spaces):
    """
    For each space, find the NEIGHBORS nearest spaces (by centroid).
    Used for the LOCAL asphalt reference: the asphalt color varies across the lot
    (wet/dry, shadow), so each space is compared only with its neighbors.
    """
    ids = list(spaces)
    centers = np.array([spaces[i].mean(axis=0) for i in ids])
    neighbors = {}
    for k, sid in enumerate(ids):
        dist = np.linalg.norm(centers - centers[k], axis=1)
        order = np.argsort(dist)[1:NEIGHBORS + 1]          # [1:] skips the space itself
        neighbors[sid] = [ids[j] for j in order]
    return neighbors


def update_local_refs(spaces, lab_crops, edge_ratio, state):
    """
    Compute the local asphalt color for each space:
    1. a representative color per space (median of subsampled pixels)
    2. among the neighbors, pick those with the lowest EDGE ratio (probably no car)
    3. the median of their colors = local reference, then smoothed across frames
    """
    if "neighbors" not in state:
        state["neighbors"] = build_neighbors(spaces)
        state["local_ref"] = {}
    reps = {sid: np.median(lab_crops[sid][::4, ::4].reshape(-1, 3), axis=0).astype(np.float32)
            for sid in spaces}
    for sid in spaces:
        near = state["neighbors"][sid]
        if len(near) < 5:
            continue                                        # too few neighbors; use the global reference
        ordered = sorted(near, key=lambda n: edge_ratio[n])
        pick = ordered[:max(3, int(len(ordered) * LOCAL_EMPTY_FRACTION))]
        ref = np.median(np.array([reps[n] for n in pick]), axis=0).astype(np.float32)
        prev = state["local_ref"].get(sid)
        state["local_ref"][sid] = ref if prev is None else (1 - REF_SMOOTH) * prev + REF_SMOOTH * ref


def detail_feature(gray_crop):
    """
    DETAIL score = gradient energy (Sobel) inside the space, normalized by brightness.
    A car has detail (windows, roof, edges) even when it is dark; asphalt, even when wet,
    is smooth and flat. This was the best feature in analyze_features.py (AUC ~1.0).
    """
    g = cv2.GaussianBlur(gray_crop, (5, 5), 0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return float(np.sqrt(gx ** 2 + gy ** 2).mean() / (g.mean() + 10.0))


def extra_features(fmask, lab_crop, reference, gray_crop):
    """
    Extra evidence to tell a DARK CAR from WET ASPHALT
    (both are dark, so brightness alone is not enough).
    Returns a dict:
      f_center  = foreign ratio in the middle part (a car sits in the middle)
      blob_frac = size of the largest foreign blob (relative to the whole space)
      solidity  = blob area / convex-hull area (flat/compact = high; ragged = low)
      chroma_f  = fraction of pixels whose COLOR (a,b) differs, not just brightness; wet asphalt stays neutral
      dL        = average brightness change (signed) from the asphalt
      detail    = gradient energy (Sobel) normalized by brightness; a car has detail (windows, roof)
    """
    h, w = fmask.shape
    total = float(fmask.size)

    # largest connected blob in the foreign mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fmask, connectivity=8)
    blob_frac, solidity = 0.0, 0.0
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        k = 1 + int(np.argmax(areas))
        blob_frac = float(areas.max()) / total
        blob = (labels == k).astype(np.uint8)
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=cv2.contourArea)
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        solidity = float(cv2.contourArea(cnt)) / hull_area if hull_area > 0 else 0.0

    # middle part (without the sides)
    y0, y1, x0, x1 = int(h * 0.15), int(h * 0.85), int(w * 0.2), int(w * 0.8)
    f_center = cv2.countNonZero(fmask[y0:y1, x0:x1]) / float((y1 - y0) * (x1 - x0))

    # color (chroma) and brightness change
    diff = lab_crop.astype(np.float32) - reference
    chroma = np.sqrt(diff[..., 1] ** 2 + diff[..., 2] ** 2)
    chroma_f = float((chroma > CHROMA_T).mean())
    dL = float(diff[..., 0].mean())

    detail = detail_feature(gray_crop)

    return {"f_center": f_center, "blob_frac": blob_frac, "solidity": solidity,
            "chroma_f": chroma_f, "dL": dL, "detail": detail}


def analyze_detail_only(frame, spaces, history, state, baseline_ids=None):
    """
    FAST path for the default rule: compute only the DETAIL score.
    The edge, Lab color, asphalt reference and foreign mask are not used by the 'detail' rule,
    so they are skipped when the Space Analysis window is closed (about 6x faster).
    Returns (status, scores, masks) -- masks is empty because nothing is shown.
    """
    gray = to_gray(frame)
    status, scores = {}, {}
    for sid, poly in spaces.items():
        d_raw = detail_feature(warp_space(gray, poly))
        # for a baseline space, cancel the detail that was already there (marking/stain)
        base = state.get("baseline_detail", {}).get(sid)
        d_now = max(0.0, d_raw - base) if base is not None else d_raw

        hist = history[sid].setdefault("detail", deque(maxlen=SMOOTH_FRAMES))
        hist.append(d_now)
        d = sum(hist) / len(hist)

        scores[sid] = (0.0, 0.0, d)
        status[sid] = d > DETAIL_T
    return status, scores, {}


def analyze_frame(frame, spaces, history, state, vacant_ids=None, baseline_ids=None):
    """
    The heavy part: analysis of every space (edges + color + classification).
    Returns (status dict, scores dict, masks dict).
    """
    gray = to_gray(frame)
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB)

    # 1. EDGE evidence for every space, and keep the Lab crops
    # gray + Lab merged into one 4-channel image so each space needs one warp (faster)
    stack = cv2.merge([gray, lab[..., 0], lab[..., 1], lab[..., 2]])
    lab_crops, gray_crops, edge_ratio, edge_mask = {}, {}, {}, {}
    for sid, poly in spaces.items():
        crop = warp_space(stack, poly)
        lab_crops[sid] = np.ascontiguousarray(crop[..., 1:4])
        gray_crops[sid] = np.ascontiguousarray(crop[..., 0])
        edge_ratio[sid], edge_mask[sid] = edge_analysis(gray_crops[sid])

    detail_raw = {sid: detail_feature(gray_crops[sid]) for sid in spaces}

    # 2. Asphalt color (smoothed across frames so it stays stable)
    asphalt = estimate_asphalt(lab_crops, edge_ratio, vacant_ids)
    if state.get("asphalt") is None:
        state["asphalt"] = asphalt
    else:
        state["asphalt"] = (1 - REF_SMOOTH) * state["asphalt"] + REF_SMOOTH * asphalt

    # 2a. Local asphalt reference per space (not used with --vacant-ids or --global-ref)
    use_local = LOCAL_REF and not vacant_ids
    if use_local:
        update_local_refs(spaces, lab_crops, edge_ratio, state)

    # 2b. Baseline: on the first frame only, save the crops of vacant spaces that have a marking/stain
    if baseline_ids and "baseline" not in state:
        # save the Lab crop AND the edge mask (dilated a little to tolerate small shakes)
        grow = np.ones((5, 5), np.uint8)
        state["baseline"] = {sid: (lab_crops[sid].copy(), cv2.dilate(edge_mask[sid], grow), detail_raw[sid])
                             for sid in baseline_ids if sid in lab_crops}
        # copy for the fast path (only the detail is needed there)
        state["baseline_detail"] = {sid: detail_raw[sid] for sid in state["baseline"]}
    baselines = state.get("baseline", {})

    # 3. FOREIGN evidence + final classification
    status, scores, masks = {}, {}, {}
    feats = {}
    for sid in spaces:
        # a space with a baseline is compared with it; otherwise with the general asphalt color
        if sid in baselines:
            reference, base_edges, base_detail = baselines[sid]
            # ignore edges already in the baseline (marking/stain); count only new ones
            emask = cv2.bitwise_and(edge_mask[sid], cv2.bitwise_not(base_edges))
            edge_now = cv2.countNonZero(emask) / float(emask.size)
            detail_now = max(0.0, detail_raw[sid] - base_detail)   # cancel the detail already in the baseline (marking)
        else:
            reference = state.get("local_ref", {}).get(sid, state["asphalt"]) if use_local else state["asphalt"]
            emask, edge_now = edge_mask[sid], edge_ratio[sid]
            detail_now = detail_raw[sid]
        foreign, fmask = foreign_analysis(lab_crops[sid], reference)

        # temporal smoothing: average over the last frames
        history[sid]["edge"].append(edge_now)
        history[sid]["foreign"].append(foreign)
        history[sid].setdefault("detail", deque(maxlen=SMOOTH_FRAMES)).append(detail_now)
        e = sum(history[sid]["edge"]) / len(history[sid]["edge"])
        f = sum(history[sid]["foreign"]) / len(history[sid]["foreign"])
        d = sum(history[sid]["detail"]) / len(history[sid]["detail"])

        scores[sid] = (e, f, d)
        masks[sid] = cv2.bitwise_or(emask, fmask)
        if RULE == "detail":
            status[sid] = d > DETAIL_T
        else:
            status[sid] = (e > OCCUPIED_RATIO) or (f > FOREIGN_RATIO)

        if EXTRA_FEATURES:
            feats[sid] = extra_features(fmask, lab_crops[sid], reference, gray_crops[sid])
            feats[sid]["e"], feats[sid]["f"] = e, f
    state["features"] = feats
    return status, scores, masks


def process_frame(frame, spaces, history, state, stabilizer=None, vacant_ids=None,
                  baseline_ids=None, analyze=True, full=True):
    """
    The whole pipeline for one frame.
    history = {id: {"edge": deque, "foreign": deque}} for smoothing.
    state   = dict holding the asphalt reference (EMA) and the per-space baselines.
    baseline_ids = spaces that are vacant in the first frame; their own look is
                   used as the reference (cancels painted markings, stains, shadows).
    analyze = False -> skip the heavy analysis and reuse the last result
              (keeps the video smooth); stabilization and drawing still run every frame.
    full    = False -> with the 'detail' rule, compute only the detail score (faster).
              This is automatic when the Space Analysis window is closed.
    Returns (annotated frame, status dict, scores dict, masks dict).
    """
    frame = resize_frame(frame)

    # 0. align to the reference frame for drone video (stabilization)
    locked = None
    if stabilizer is not None:
        frame, locked = stabilizer.align(frame)

    # 1-3. analysis (only every N frames when analyze_every > 1)
    if analyze or "last" not in state:
        # the first frame is always full, because the asphalt reference and baseline come from it
        if full or RULE != "detail" or EXTRA_FEATURES or "last" not in state:
            state["last"] = analyze_frame(frame, spaces, history, state, vacant_ids, baseline_ids)
        else:
            state["last"] = analyze_detail_only(frame, spaces, history, state, baseline_ids)
        state["analyzed"] = True
    else:
        state["analyzed"] = False
    status, scores, masks = state["last"]

    out = draw_spaces(frame, spaces, status)
    out = draw_dashboard(out, len(spaces), sum(status.values()), locked)
    return out, status, scores, masks


def main():
    global OCCUPIED_RATIO, FOREIGN_RATIO, DELTA_T, FRAME_WIDTH, LOCAL_REF, ANALYSIS_VIEW_H, RULE, DETAIL_T
    args = parse_args()
    if args.threshold is not None:
        OCCUPIED_RATIO = args.threshold
    if args.foreign is not None:
        FOREIGN_RATIO = args.foreign
    if args.delta is not None:
        DELTA_T = args.delta
    if args.global_ref:
        LOCAL_REF = False
    RULE = args.rule
    if args.detail is not None:
        DETAIL_T = args.detail
    # keep the analysis window inside the screen
    ANALYSIS_VIEW_H = min(ANALYSIS_VIEW_H, int(screen_size()[1] * 0.72))

    if args.rule == "detail" and args.detail is None:
        print(f"Gigamit ang default nga --detail {DETAIL_T}. Kuhaa ang husto nga numero para sa imong video "
              f"gamit ang: python evaluate_frames.py --source <video> --labels labels.json --sweep")

    if not os.path.exists(args.spaces):
        print(f"Wala ang {args.spaces}. Padagana una ang select_spaces.py.")
        return
    spaces, FRAME_WIDTH = load_spaces(args.spaces)   # same width the spaces were clicked at
    history = {sid: {"edge": deque(maxlen=SMOOTH_FRAMES),
                     "foreign": deque(maxlen=SMOOTH_FRAMES)} for sid in spaces}
    state = {"asphalt": None}

    # image = one frame processed again and again; video/webcam = every frame
    static_image = None
    cap = None
    first = None
    stabilizer = None
    if is_image(args.source):
        static_image = cv2.imread(args.source)
        if static_image is None:
            print("Dili ma-open ang image:", args.source)
            return
    else:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        ok, first = cap.read()
        if not ok:
            print("Dili ma-open ang source:", args.source)
            return
        # the first frame is the stabilizer's reference (also the one select_spaces.py uses)
        if not args.no_stabilize:
            stabilizer = Stabilizer(resize_frame(first))

    paused, show_debug, ended = False, True, False
    frame_no = 0
    out = status = scores = masks = grid = None
    fps, last_t = 0.0, time.time()
    disp_scale = None          # set on the first frame

    while True:
        if not paused and not ended:
            if static_image is not None:
                frame = static_image
            elif first is not None:
                frame, first = first, None          # use the reference frame first
            else:
                # skip (speed - 1) frames with grab() -- faster, because they are not processed
                for _ in range(max(args.speed, 1) - 1):
                    cap.grab()
                ok, frame = cap.read()
                if not ok:
                    ended = True
                    print("Tapos na ang video. Pindota ang 'q' para gawas.")
                    continue
            frame_no += 1
            raw_frame = (frame_no - 1) * max(args.speed, 1) + 1   # real frame number in the video
            # image = always analyze; video = every N frames
            do_analyze = static_image is not None or (frame_no - 1) % max(args.analyze_every, 1) == 0
            out, status, scores, masks = process_frame(
                frame, spaces, history, state, stabilizer, args.vacant_ids, args.baseline_ids,
                do_analyze, full=show_debug)

            # FPS (smoothed) -- shown under the dashboard
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_t, 1e-6)) if fps else 1.0 / max(now - last_t, 1e-6)
            last_t = now
            cv2.putText(out, f"FPS: {fps:.0f}", (12, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
            cv2.putText(out, f"Frame: {raw_frame}", (12, 188), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)

            # rebuild the analysis grid only after a new analysis that has masks
            if masks and (state.get("analyzed") or grid is None):
                grid = build_analysis_view(masks, scores, status)

            # in image mode, evaluate the first frame automatically when labels are given
            if static_image is not None and frame_no == 1 and args.labels:
                evaluate(status, args.labels, args.source, frame_no)

        # fit to the screen (display only; screenshots and processing stay full size)
        if disp_scale is None:
            disp_scale = fit_scale(out.shape[1], out.shape[0], args.scale)
            cv2.namedWindow("SmartPark")
            cv2.moveWindow("SmartPark", 0, 0)            # place at the top-left so the title bar is visible
            print(f"Display scale: {disp_scale:.2f} (usba gamit ang --scale, o '-' ug '=' nga keys)")
        cv2.imshow("SmartPark", to_display(out, disp_scale))
        if show_debug and grid is not None:
            show_analysis(grid)

        # image = 30 ms so it doesn't hog the CPU; video = 1 ms so it adds no delay
        key = cv2.waitKey(30 if static_image is not None else 1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            show_debug = not show_debug
            if show_debug:
                state.pop("last", None)    # force a full analysis so there are masks to show
            else:
                close_analysis()
                grid = None
        elif key == ord("s"):
            os.makedirs(SCREENSHOT_DIR, exist_ok=True)
            path = os.path.join(SCREENSHOT_DIR, datetime.now().strftime("smartpark_%Y%m%d_%H%M%S.png"))
            cv2.imwrite(path, out)
            print(f"Saved: {path} (frame {raw_frame})")
        elif key == ord("-"):                  # make the display smaller
            disp_scale = max(0.2, disp_scale * 0.9)
        elif key == ord("=") or key == ord("+"):   # make the display larger
            disp_scale = min(2.0, disp_scale * 1.1)
        elif key == ord("l"):
            # draft labels from the current result; CHECK them and fix the wrong ones by hand
            draft = {str(sid): ("occupied" if status[sid] else "vacant") for sid in sorted(status)}
            with open("labels_draft.json", "w", encoding="utf-8") as f:
                json.dump(draft, f, indent=2)
            print(f"Na-save ang labels_draft.json para sa FRAME {raw_frame}. "
                  f"Susiha ang matag space ug ayuha ang sayop, dayon i-rename ngadto sa labels.json. "
                  f"Para sa tune.py / analyze_features.py gamita ang --frame {raw_frame}")
        elif key == ord("e"):
            if args.labels:
                evaluate(status, args.labels, args.source, raw_frame)
            else:
                print("Walay --labels file para sa evaluation.")

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()