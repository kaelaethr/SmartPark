"""
SmartPark: A Computer Vision-Based Parking Space Occupancy Monitoring System
CSC 126 - Computer Vision Midterm Project

Unsay buhaton ani:
    Basahon ang parking lot image/video gikan sa fixed nga camera, tan-awon
    ang matag parking space (gi-define sa spaces.json), ug i-classify kung
    OCCUPIED o VACANT. Naay colored overlay ug dashboard (total, occupied,
    vacant, occupancy %).

Mga topic gikan sa Laboratory nga gigamit:
    a. Image Operations              -> resize, grayscale, Gaussian/median blur
    b. Image Segmentation            -> adaptive thresholding + morphology
    d. Image Analysis & Transformation -> perspective warp sa matag space,
                                         pixel-ratio analysis, contour/polygon drawing
    +  Frame stabilization (drone drift) -> ORB feature matching + RANSAC affine transform

Pamaagi (matag space):
    1. I-align ang frame balik sa unang frame (stabilizer) kay mo-uyog ang drone
    2. Kuhaa ang polygon sa space ug i-warp (perspective transform) isip tul-id nga rectangle
    3. Kuwentahon ang DETAIL score: gradient energy (Sobel) nga gi-normalize sa brightness.
       Ang sakyanan naay detalye (bintana, atop, gilid); ang aspalto -- bisan basa ug ngitngit --
       hapsay ug patag.
    4. Kung ang DETAIL score > DETAIL_T -> OCCUPIED        (default nga rule)

    Ang daan nga rule (--rule classic) naggamit og EDGE ratio + FOREIGN kolor ratio.
    Gibilin kini para sa comparison sa documentation; mas dali ni ma-fool sa basa nga aspalto.

Ngano nga DETAIL ang gigamit: sa analyze_features.py, ang detail score ra ang nakalahi sa
occupied ug vacant nga walay sayop (AUC 1.000) sa 286 ka na-label nga spaces; ang edge ug
kolor nga features naabot ra og ~85%.

Run:
    python select_spaces.py --source sample_inputs/lot.jpg     (una, i-define ang spaces)
    python smartpark.py --source sample_inputs/lot.jpg --labels labels.json
    python smartpark.py --source sample_inputs/lot.mp4

Controls:
    q / ESC = gawas      s = save screenshot     d = show/hide analysis view (naay scroll slider / mouse wheel kung daghan ang spaces)
    e = evaluate (kung naay --labels)             SPACE = pause / resume
    - / = = paghimo og mas gamay / mas dako ang display
    l = save labels_draft.json gikan sa kasamtangan nga resulta (para ayuhon nimo)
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
# SETTINGS (i-tune base sa imong video/lighting)
# ---------------------------------------------------------------
FRAME_WIDTH = 1440         # width para sa select_spaces.py. Ang smartpark.py mo-basa na sa width gikan sa spaces.json
WARP_W, WARP_H = 80, 120   # gidak-on sa rectangle human ma-warp ang space
INSET = 0.12               # i-crop ang 12% sa kilid aron dili makuha ang puti nga linya sa parking
BLOCK_SIZE = 25            # adaptive threshold neighborhood (odd)
C_CONST = 16               # gikuha gikan sa mean; mas taas = mas gamay ang makuha nga edges
OCCUPIED_RATIO = 0.12      # kung mas taas ani ang EDGE ratio, occupied na
FOREIGN_RATIO = 0.40       # kung mas taas ani ang FOREIGN ratio, occupied na
DELTA_T = 14               # unsa kalayo (Lab distance) ang kolor gikan sa aspalto para maisip nga "lahi"
L_WEIGHT = 0.5             # gamayon ang epekto sa brightness (L) aron dili ma-fool sa shadow/basa nga aspalto
VACANT_REF_FRACTION = 0.25 # ang pinakaubos nga 25% sa EDGE ratio gamiton isip reference sa aspalto
LOCAL_REF = True           # True = kada space naay kaugalingong asphalt reference gikan sa silingan niini
NEIGHBORS = 30             # pila ka pinakaduol nga spaces ang gamiton para sa local reference
LOCAL_EMPTY_FRACTION = 0.3 # sa mga silingan, ang pinakaubos nga 30% sa EDGE ratio ang gamiton
RULE = "detail"            # "detail" = gamiton ang detail/texture score (default); "classic" = edge + kolor
DETAIL_T = 0.15            # kung mas taas ani ang DETAIL score, occupied na (gikan sa analyze_features.py)
EXTRA_FEATURES = False     # True = kuwentahon usab ang dugang nga features (para sa analyze_features.py)
CHROMA_T = 6               # unsa kalayo ang chroma (a,b) gikan sa aspalto para maisip nga "may kolor"
STAB_SCALE = 0.5           # gidak-on sa image nga gamiton sa stabilizer (0.5 = katunga)
REF_SMOOTH = 0.1           # unsa kapaspas mo-update ang reference nga kolor sa aspalto (0-1)
SMOOTH_FRAMES = 7          # average sa katapusang N frames para dili mag-flicker (video)

ANALYSIS_WINDOW = "Space Analysis"
ANALYSIS_VIEW_H = 800      # taas sa makita nga bahin sa analysis window (ang lapas ma-scroll)

SCREENSHOT_DIR = "outputs"
REPORT_FILE = "evaluation_report.txt"

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")

# Mga kolor (BGR)
GREEN = (0, 200, 0)
RED = (0, 0, 255)
WHITE = (255, 255, 255)
YELLOW_T = (0, 220, 255)
BLACK = (0, 0, 0)


# ---------------------------------------------------------------
# SOURCE HANDLING
# ---------------------------------------------------------------
def screen_size():
    """Kuhaa ang screen size (width, height). Fallback = 1366x768 kung dili ma-detect."""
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
    Unsa ka gamay ang i-display aron mohaum sa screen (dili ma-cut off).
    Dili mo-upscale (max 1.0) gawas kung naay --scale override.
    Gi-reserve ang lugar para sa taskbar ug title bar.
    """
    if override:
        return override
    sw, sh = screen_size()
    return min(1.0, (sw * 0.95) / width, (sh * 0.82) / height)


def to_display(img, scale):
    """I-resize ang kopya para sa display lang. Ang original (para sa screenshot) dili mausab."""
    if abs(scale - 1.0) < 1e-3:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def parse_args():
    parser = argparse.ArgumentParser(description="SmartPark - Parking Occupancy Monitor")
    parser.add_argument("--source", required=True,
                        help="path sa image o video (o 0 para webcam)")
    parser.add_argument("--spaces", default="spaces.json",
                        help="JSON file sa mga parking space polygons")
    parser.add_argument("--threshold", type=float, default=None,
                        help="i-override ang OCCUPIED_RATIO (edge) para sa tuning")
    parser.add_argument("--foreign", type=float, default=None,
                        help="i-override ang FOREIGN_RATIO (kolor) para sa tuning")
    parser.add_argument("--delta", type=float, default=None,
                        help="i-override ang DELTA_T (Lab distance) para sa tuning")
    parser.add_argument("--vacant-ids", type=int, nargs="+", default=None,
                        help="mga space ID nga sigurado nimo nga VACANT (para sa asphalt reference)")
    parser.add_argument("--baseline-ids", type=int, nargs="+", default=None,
                        help="mga space ID nga VACANT sa unang frame pero naay marking/mantsa/anino; "
                             "i-save ang ilang itsura isip baseline para dili ma-false positive")
    parser.add_argument("--speed", type=int, default=1,
                        help="playback speed para sa video: 2 = proseso kada 2nd frame (x2 paspas)")
    parser.add_argument("--rule", choices=["detail", "classic"], default="detail",
                        help="detail = texture score (default); classic = edge + kolor (daan nga pamaagi)")
    parser.add_argument("--detail", type=float, default=None,
                        help="i-override ang DETAIL_T (threshold sa detail score)")
    parser.add_argument("--scale", type=float, default=None,
                        help="gidak-on sa display window (pananglitan 0.7). Default: awtomatiko aron mohaum sa screen")
    parser.add_argument("--analyze-every", type=int, default=3,
                        help="i-analyze ang spaces kada N ka frames (default 3). Mas taas = mas smooth ang video, "
                             "apan mas hinay mo-update ang pula/berde")
    parser.add_argument("--global-ref", action="store_true",
                        help="gamiton ang usa ra ka asphalt color para sa tibuok lot (dili local)")
    parser.add_argument("--no-stabilize", action="store_true",
                        help="i-off ang drone drift correction")
    parser.add_argument("--labels", default=None,
                        help="JSON file sa manual nga labels (para evaluation)")
    return parser.parse_args()


def is_image(source):
    """Image ba ang source (base sa extension)?"""
    return source.lower().endswith(IMAGE_EXT)


def resize_frame(frame):
    """Image Operation: i-resize ang frame ngadto sa FRAME_WIDTH (gamiton sa tanan nga scripts)."""
    h, w = frame.shape[:2]
    scale = FRAME_WIDTH / w
    return cv2.resize(frame, (FRAME_WIDTH, int(h * scale)))


def read_first_frame(source):
    """Kuhaa ang una nga frame gikan sa image/video/webcam. Gamit sa select_spaces.py."""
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
    I-sunod ang 4 ka punto: top-left, top-right, bottom-right, bottom-left.
    Importante ni para dili ma-twist ang perspective warp.
    """
    pts = np.array(pts, dtype="float32")
    s = pts.sum(axis=1)                  # x + y
    d = np.diff(pts, axis=1).ravel()     # y - x
    return np.array([pts[np.argmin(s)],  # top-left = pinakagamay nga sum
                     pts[np.argmin(d)],  # top-right
                     pts[np.argmax(s)],  # bottom-right
                     pts[np.argmax(d)]], # bottom-left
                    dtype="float32")


def load_spaces(path):
    """
    Basaha ang spaces.json.
    Mo-return og (dict {id: 4x2 float32 array}, frame_width nga gigamit sa pag-click).
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    spaces = {int(sid): order_points(poly) for sid, poly in data["spaces"].items()}
    return spaces, int(data.get("frame_width", FRAME_WIDTH))


# ---------------------------------------------------------------
# a. IMAGE OPERATIONS
# ---------------------------------------------------------------
def to_gray(frame):
    """Grayscale + gamay nga blur para mawala ang noise."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (3, 3), 0)


# ---------------------------------------------------------------
# d. IMAGE ANALYSIS AND TRANSFORMATION  +  b. IMAGE SEGMENTATION
# ---------------------------------------------------------------
_matrix_cache = {}   # {polygon bytes: perspective matrix} -- dili mausab ang polygon, mao nga usa ra ang kuwenta


def warp_space(img, polygon):
    """
    Perspective transform: himoong tul-id nga rectangle ang tilted nga parking space
    aron parehas ang gidak-on sa tanan, ug dali ma-analyze.
    Mo-work sa gray, kolor, o multi-channel (hangtod 4) nga image.
    """
    key = polygon.tobytes()
    matrix = _matrix_cache.get(key)
    if matrix is None:
        dst = np.array([[0, 0], [WARP_W - 1, 0],
                        [WARP_W - 1, WARP_H - 1], [0, WARP_H - 1]], dtype="float32")
        matrix = cv2.getPerspectiveTransform(polygon, dst)
        _matrix_cache[key] = matrix
    warped = cv2.warpPerspective(img, matrix, (WARP_W, WARP_H))

    # i-crop ang kilid (INSET) aron dili mahilambigit ang painted lines
    mx, my = int(WARP_W * INSET), int(WARP_H * INSET)
    return warped[my:WARP_H - my, mx:WARP_W - mx]


def edge_analysis(gray_crop):
    """
    EDGE evidence:
    - median blur (3x3) para limpyo; mas paspas kay sa 5x5
    - adaptive threshold (inverse) -> puti ang edges/texture
    - morphological close para ma-konek ang gisi-gisi nga edges
    Mo-return og (white_ratio, threshold_image).
    """
    crop = cv2.medianBlur(gray_crop, 3)
    thresh = cv2.adaptiveThreshold(crop, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, BLOCK_SIZE, C_CONST)
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return cv2.countNonZero(thresh) / float(thresh.size), thresh


def estimate_asphalt(lab_crops, edge_ratios, vacant_ids):
    """
    Pangitaa ang kolor sa aspalto (Lab) gikan sa mga space nga lagmit walay sakyanan.
    - kung naay --vacant-ids, kadto ang gamiton
    - kung wala, kuhaa ang mga space nga pinakagamay ang EDGE ratio
    Median sa tanang pixels aron dili maapektohan sa gamay nga dumot/anino.
    """
    ids = [i for i in (vacant_ids or []) if i in lab_crops]
    if not ids:
        # walay --vacant-ids (o sayop ang gihatag nga IDs) -> gamita ang pinakagamay og edges
        ordered = sorted(edge_ratios, key=edge_ratios.get)
        ids = ordered[:max(3, int(len(ordered) * VACANT_REF_FRACTION))]
    pixels = np.concatenate([lab_crops[i].reshape(-1, 3) for i in ids])
    return np.median(pixels, axis=0).astype(np.float32)


def foreign_analysis(lab_crop, asphalt):
    """
    FOREIGN evidence (segmentation pinaagi sa kolor):
    Kuwentahon ang Lab distance sa matag pixel gikan sa kolor sa aspalto.
    Ang pixel nga layo = "lahi" (bahin sa sakyanan). Mo-work kini bisan ngitngit
    o patag ang atop sa sakyanan, basta lahi ang kolor sa aspalto.
    Ang asphalt pwede usa ka kolor (3 ka numero) o baseline crop (per-pixel) nga parehas ang gidak-on.
    Mo-return og (foreign_ratio, mask).
    """
    diff = lab_crop.astype(np.float32) - asphalt
    dist = np.sqrt((diff[..., 0] * L_WEIGHT) ** 2 + diff[..., 1] ** 2 + diff[..., 2] ** 2)
    mask = (dist > DELTA_T).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # tangtangon ang noise
    return cv2.countNonZero(mask) / float(mask.size), mask


# ---------------------------------------------------------------
# FRAME STABILIZATION (para sa drone drift)
# ---------------------------------------------------------------
class Stabilizer:
    """
    Ang drone mo-uyog tungod sa hangin, mao nga mo-shift ang parking spaces sa frame.
    Solusyon: i-align ang matag frame balik sa una nga frame (reference).
    Pamaagi: ORB features -> match -> RANSAC estimateAffinePartial2D (shift/rotate/scale) -> warpAffine.
    Ang RANSAC mo-ignore sa mga sakyanan nga naglihok (outliers).
    """

    def __init__(self, ref_frame):
        self.orb = cv2.ORB_create(1200)    # gamay nga features + gamay nga image = paspas ang matching
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref_kp, self.ref_des = self.orb.detectAndCompute(self._small_gray(ref_frame), None)
        self.last_M = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        self.locked = True

    @staticmethod
    def _small_gray(frame):
        """Grayscale ug i-half ang gidak-on; 3x mas paspas ang ORB, igo ra gihapon ang katukma sa drift."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, None, fx=STAB_SCALE, fy=STAB_SCALE, interpolation=cv2.INTER_AREA)

    def align(self, frame):
        """Mo-return og (aligned frame, locked). locked=False kung wala ma-match ug gigamit ang last nga transform."""
        h, w = frame.shape[:2]
        kp, des = self.orb.detectAndCompute(self._small_gray(frame), None)
        self.locked = False

        if des is not None and self.ref_des is not None:
            matches = sorted(self.matcher.match(des, self.ref_des), key=lambda m: m.distance)[:400]
            if len(matches) >= 20:
                # i-balik sa tibuok gidak-on ang coordinates (÷ STAB_SCALE) aron ang transform para sa full frame
                src = np.float32([kp[m.queryIdx].pt for m in matches]) / STAB_SCALE
                dst = np.float32([self.ref_kp[m.trainIdx].pt for m in matches]) / STAB_SCALE
                M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                         ransacReprojThreshold=3.0)
                # sanity check: igo nga inliers ug dili grabe ang scale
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
    """Pintura ang polygon sa matag space: pula = occupied, berde = vacant."""
    overlay = frame.copy()
    for sid, poly in spaces.items():
        color = RED if status[sid] else GREEN
        pts = poly.astype(np.int32)
        cv2.fillPoly(overlay, [pts], color)           # fill (semi-transparent ra unya)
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
    """Dashboard sa ibabaw-wala: total, occupied, vacant, occupancy %."""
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

    # status sa stabilizer (para sa drone)
    if locked is not None:
        text, color = ("Stabilizer: LOCKED", GREEN) if locked else ("Stabilizer: LOST", RED)
        cv2.putText(frame, text, (12, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return frame


def build_analysis_view(masks, scores, status, cols=10):
    """
    Grid sa segmentation sa matag space (edges OR foreign-color mask).
    Ubos sa matag tile: d = DETAIL score (gamiton sa default nga rule), e = EDGE ratio, f = FOREIGN ratio.
    Maayo ni para sa demo, tuning, ug documentation screenshots.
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

    # i-pad aron kompleto ang last row
    while len(tiles) % cols != 0:
        tiles.append(np.zeros((100, 80, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


# ---------------------------------------------------------------
# EVALUATION (kumpara sa manual labels)
# ---------------------------------------------------------------
def evaluate(status, labels_path, source, frame_no):
    """
    Ikumpara ang resulta sa program vs manual labels.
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
# state sa scrolling sa Space Analysis window
scroll = {"y": 0, "max": 0, "open": False}


def on_scroll_bar(value):
    """Callback sa slider: i-save ang bag-ong scroll position."""
    scroll["y"] = value


def on_analysis_mouse(event, x, y, flags, param):
    """Mouse wheel scroll sulod sa analysis window."""
    if event == cv2.EVENT_MOUSEWHEEL:
        # positive ang delta kung pataas ang wheel
        if hasattr(cv2, "getMouseWheelDelta"):
            up = cv2.getMouseWheelDelta(flags) > 0
        else:
            up = flags > 0
        new_y = int(np.clip(scroll["y"] + (-100 if up else 100), 0, scroll["max"]))
        scroll["y"] = new_y
        cv2.setTrackbarPos("scroll", ANALYSIS_WINDOW, new_y)    # i-sync ang slider


def show_analysis(grid):
    """
    Ipakita ang analysis grid. Kung taas kaayo (daghang spaces), 800px ra ang makita
    ug naay slider ug mouse wheel para mo-scroll.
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
    """Isira ang analysis window (para ma-recreate ang slider sa sunod nga pag-open)."""
    cv2.destroyWindow(ANALYSIS_WINDOW)
    scroll["open"] = False


def build_neighbors(spaces):
    """
    Para sa matag space, pangitaa ang NEIGHBORS ka pinakaduol nga spaces (base sa centroid).
    Gamiton ni para sa LOCAL asphalt reference: ang aspalto lahi-lahi ang kolor sa lot
    (basa/uga, anino), mao nga ang silingan ra ang itandi.
    """
    ids = list(spaces)
    centers = np.array([spaces[i].mean(axis=0) for i in ids])
    neighbors = {}
    for k, sid in enumerate(ids):
        dist = np.linalg.norm(centers - centers[k], axis=1)
        order = np.argsort(dist)[1:NEIGHBORS + 1]          # [1:] aron dili iapil ang kaugalingon
        neighbors[sid] = [ids[j] for j in order]
    return neighbors


def update_local_refs(spaces, lab_crops, edge_ratio, state):
    """
    Kuwentahon ang local asphalt color sa matag space:
    1. representative nga kolor sa matag space (median sa subsampled pixels)
    2. sa mga silingan, pilia ang pinakaubos ang EDGE ratio (lagmit walay sakyanan)
    3. median sa ilang kolor = local reference, dayon i-smooth sa taliwala sa frames
    """
    if "neighbors" not in state:
        state["neighbors"] = build_neighbors(spaces)
        state["local_ref"] = {}
    reps = {sid: np.median(lab_crops[sid][::4, ::4].reshape(-1, 3), axis=0).astype(np.float32)
            for sid in spaces}
    for sid in spaces:
        near = state["neighbors"][sid]
        if len(near) < 5:
            continue                                        # kulang ang silingan; gamiton ang global
        ordered = sorted(near, key=lambda n: edge_ratio[n])
        pick = ordered[:max(3, int(len(ordered) * LOCAL_EMPTY_FRACTION))]
        ref = np.median(np.array([reps[n] for n in pick]), axis=0).astype(np.float32)
        prev = state["local_ref"].get(sid)
        state["local_ref"][sid] = ref if prev is None else (1 - REF_SMOOTH) * prev + REF_SMOOTH * ref


def detail_feature(gray_crop):
    """
    DETAIL score = gradient energy (Sobel) sa space, gi-normalize sa brightness.
    Ang sakyanan naay detalye (bintana, atop, gilid), bisan ngitngit; ang aspalto, bisan basa,
    hapsay ug patag. Mao ni ang labing maayo nga feature sa analyze_features.py (AUC ~1.0).
    """
    g = cv2.GaussianBlur(gray_crop, (5, 5), 0).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return float(np.sqrt(gx ** 2 + gy ** 2).mean() / (g.mean() + 10.0))


def extra_features(fmask, lab_crop, reference, gray_crop):
    """
    Dugang nga ebidensya aron mailhan ang NGITNGIT NGA SAKYANAN gikan sa BASA NGA ASPALTO
    (parehas silang ngitngit, mao nga dili igo ang brightness ra).
    Mo-return og dict:
      f_center  = foreign ratio sa tungatunga nga bahin (ang sakyanan naa sa tunga)
      blob_frac = gidak-on sa pinakadako nga foreign blob (kompara sa tibuok space)
      solidity  = area / convex-hull area sa blob (patag/compact = taas; guot-guot = ubos)
      chroma_f  = pila ka pixels ang lahi ang KOLOR (a,b), dili lang brightness; ang basa nga aspalto neutral gihapon
      dL        = average nga kausaban sa brightness (signed) gikan sa aspalto
      detail    = gradient energy (Sobel) nga gi-normalize sa brightness; ang sakyanan naay detalye (bintana, atop)
    """
    h, w = fmask.shape
    total = float(fmask.size)

    # largest connected blob sa foreign mask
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

    # tungatunga nga bahin (gawas ang kilid)
    y0, y1, x0, x1 = int(h * 0.15), int(h * 0.85), int(w * 0.2), int(w * 0.8)
    f_center = cv2.countNonZero(fmask[y0:y1, x0:x1]) / float((y1 - y0) * (x1 - x0))

    # kolor (chroma) ug brightness nga kausaban
    diff = lab_crop.astype(np.float32) - reference
    chroma = np.sqrt(diff[..., 1] ** 2 + diff[..., 2] ** 2)
    chroma_f = float((chroma > CHROMA_T).mean())
    dL = float(diff[..., 0].mean())

    detail = detail_feature(gray_crop)

    return {"f_center": f_center, "blob_frac": blob_frac, "solidity": solidity,
            "chroma_f": chroma_f, "dL": dL, "detail": detail}


def analyze_detail_only(frame, spaces, history, state, baseline_ids=None):
    """
    PASPAS nga path para sa default nga rule: ang DETAIL score ra ang kuwentahon.
    Ang edge, Lab kolor, asphalt reference ug foreign mask wala gamita sa 'detail' nga rule,
    mao nga laktawan na kung dili abli ang Space Analysis window (mga 6x mas paspas).
    Mo-return og (status, scores, masks) -- walay sulod ang masks kay walay ipakita.
    """
    gray = to_gray(frame)
    status, scores = {}, {}
    for sid, poly in spaces.items():
        d_raw = detail_feature(warp_space(gray, poly))
        # kung baseline ang space, i-cancel ang detail nga naa na didto (marking/mantsa)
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
    Ang bug-at nga bahin: analysis sa matag space (edges + kolor + classification).
    Mo-return og (status dict, scores dict, masks dict).
    """
    gray = to_gray(frame)
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB)

    # 1. EDGE evidence sa matag space, ug i-save ang Lab crops
    # gray + Lab i-merge sa 4-channel image aron usa ra ka warp kada space (mas paspas)
    stack = cv2.merge([gray, lab[..., 0], lab[..., 1], lab[..., 2]])
    lab_crops, gray_crops, edge_ratio, edge_mask = {}, {}, {}, {}
    for sid, poly in spaces.items():
        crop = warp_space(stack, poly)
        lab_crops[sid] = np.ascontiguousarray(crop[..., 1:4])
        gray_crops[sid] = np.ascontiguousarray(crop[..., 0])
        edge_ratio[sid], edge_mask[sid] = edge_analysis(gray_crops[sid])

    detail_raw = {sid: detail_feature(gray_crops[sid]) for sid in spaces}

    # 2. Kolor sa aspalto (i-smooth sa taliwala sa frames para stable)
    asphalt = estimate_asphalt(lab_crops, edge_ratio, vacant_ids)
    if state.get("asphalt") is None:
        state["asphalt"] = asphalt
    else:
        state["asphalt"] = (1 - REF_SMOOTH) * state["asphalt"] + REF_SMOOTH * asphalt

    # 2a. Local asphalt reference kada space (dili ni gamiton kung naay --vacant-ids o --global-ref)
    use_local = LOCAL_REF and not vacant_ids
    if use_local:
        update_local_refs(spaces, lab_crops, edge_ratio, state)

    # 2b. Baseline: sa unang frame ra, i-save ang crop sa mga vacant nga space nga naay marking/mantsa
    if baseline_ids and "baseline" not in state:
        # i-save ang Lab crop UG ang edge mask (dilated gamay para sa tolerance sa gamay nga uyog)
        grow = np.ones((5, 5), np.uint8)
        state["baseline"] = {sid: (lab_crops[sid].copy(), cv2.dilate(edge_mask[sid], grow), detail_raw[sid])
                             for sid in baseline_ids if sid in lab_crops}
        # kopya para sa paspas nga path (detail ra ang gikinahanglan didto)
        state["baseline_detail"] = {sid: detail_raw[sid] for sid in state["baseline"]}
    baselines = state.get("baseline", {})

    # 3. FOREIGN evidence + final classification
    status, scores, masks = {}, {}, {}
    feats = {}
    for sid in spaces:
        # kung naay baseline ang space, kini ang itandi; kung wala, ang general nga asphalt color
        if sid in baselines:
            reference, base_edges, base_detail = baselines[sid]
            # edges nga naa na sa baseline (marking/mantsa) i-ignore; ang bag-o ra ang isipon
            emask = cv2.bitwise_and(edge_mask[sid], cv2.bitwise_not(base_edges))
            edge_now = cv2.countNonZero(emask) / float(emask.size)
            detail_now = max(0.0, detail_raw[sid] - base_detail)   # i-cancel ang detail nga naa na sa baseline (marking)
        else:
            reference = state.get("local_ref", {}).get(sid, state["asphalt"]) if use_local else state["asphalt"]
            emask, edge_now = edge_mask[sid], edge_ratio[sid]
            detail_now = detail_raw[sid]
        foreign, fmask = foreign_analysis(lab_crops[sid], reference)

        # temporal smoothing: average sa katapusang frames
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
    Tibuok pipeline para sa usa ka frame.
    history = {id: {"edge": deque, "foreign": deque}} para sa smoothing.
    state   = dict nga nagdala sa asphalt reference (EMA) ug sa per-space baselines.
    baseline_ids = mga space nga vacant sa unang frame; ang ilang kaugalingong itsura ang
                   gamiton nga reference (cancel sa painted marking, mantsa, anino).
    analyze = False -> laktawan ang bug-at nga analysis ug gamiton ang katapusang resulta
              (para smooth ang video); ang stabilization ug drawing mo-padayon kada frame.
    full    = False -> kung 'detail' ang rule, ang detail score ra ang kuwentahon (mas paspas).
              Automatic ni kung sirado ang Space Analysis window.
    Mo-return og (annotated frame, status dict, scores dict, masks dict).
    """
    frame = resize_frame(frame)

    # 0. i-align sa reference frame kung drone video (stabilization)
    locked = None
    if stabilizer is not None:
        frame, locked = stabilizer.align(frame)

    # 1-3. analysis (kada N ka frames lang kung analyze_every > 1)
    if analyze or "last" not in state:
        # ang unang frame kanunay full, kay didto gikuha ang asphalt reference ug baseline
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
    # ayaw ipalapas ang analysis window sa screen
    ANALYSIS_VIEW_H = min(ANALYSIS_VIEW_H, int(screen_size()[1] * 0.72))

    if args.rule == "detail" and args.detail is None:
        print(f"Gigamit ang default nga --detail {DETAIL_T}. Kuhaa ang husto nga numero para sa imong video "
              f"gamit ang: python evaluate_frames.py --source <video> --labels labels.json --sweep")

    if not os.path.exists(args.spaces):
        print(f"Wala ang {args.spaces}. Padagana una ang select_spaces.py.")
        return
    spaces, FRAME_WIDTH = load_spaces(args.spaces)   # parehas nga width sa gigamit sa pag-click
    history = {sid: {"edge": deque(maxlen=SMOOTH_FRAMES),
                     "foreign": deque(maxlen=SMOOTH_FRAMES)} for sid in spaces}
    state = {"asphalt": None}

    # image = usa ra ka frame nga balik-balikon; video/webcam = kada frame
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
        # ang una nga frame mao ang reference sa stabilizer (kini usab ang gigamit sa select_spaces.py)
        if not args.no_stabilize:
            stabilizer = Stabilizer(resize_frame(first))

    paused, show_debug, ended = False, True, False
    frame_no = 0
    out = status = scores = masks = grid = None
    fps, last_t = 0.0, time.time()
    disp_scale = None          # i-set sa unang frame

    while True:
        if not paused and not ended:
            if static_image is not None:
                frame = static_image
            elif first is not None:
                frame, first = first, None          # gamiton una ang reference frame
            else:
                # laktawan ang (speed - 1) ka frames gamit ang grab() -- mas paspas kay dili i-proseso
                for _ in range(max(args.speed, 1) - 1):
                    cap.grab()
                ok, frame = cap.read()
                if not ok:
                    ended = True
                    print("Tapos na ang video. Pindota ang 'q' para gawas.")
                    continue
            frame_no += 1
            raw_frame = (frame_no - 1) * max(args.speed, 1) + 1   # tinuod nga frame number sa video
            # image = kanunay i-analyze; video = kada N ka frames
            do_analyze = static_image is not None or (frame_no - 1) % max(args.analyze_every, 1) == 0
            out, status, scores, masks = process_frame(
                frame, spaces, history, state, stabilizer, args.vacant_ids, args.baseline_ids,
                do_analyze, full=show_debug)

            # FPS (smoothed) -- ipakita sa ilawom sa dashboard
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_t, 1e-6)) if fps else 1.0 / max(now - last_t, 1e-6)
            last_t = now
            cv2.putText(out, f"FPS: {fps:.0f}", (12, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
            cv2.putText(out, f"Frame: {raw_frame}", (12, 188), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)

            # i-rebuild lang ang analysis grid kung bag-o ang analysis ug naay masks
            if masks and (state.get("analyzed") or grid is None):
                grid = build_analysis_view(masks, scores, status)

            # sa image mode, auto-evaluate sa una nga frame kung naay labels
            if static_image is not None and frame_no == 1 and args.labels:
                evaluate(status, args.labels, args.source, frame_no)

        # i-fit sa screen (display ra; ang screenshot ug processing full-size gihapon)
        if disp_scale is None:
            disp_scale = fit_scale(out.shape[1], out.shape[0], args.scale)
            cv2.namedWindow("SmartPark")
            cv2.moveWindow("SmartPark", 0, 0)            # ibutang sa top-left aron makita ang title bar
            print(f"Display scale: {disp_scale:.2f} (usba gamit ang --scale, o '-' ug '=' nga keys)")
        cv2.imshow("SmartPark", to_display(out, disp_scale))
        if show_debug and grid is not None:
            show_analysis(grid)

        # image = 30ms para dili mag-hog sa CPU; video = 1ms para dili madugangan ang kahinay
        key = cv2.waitKey(30 if static_image is not None else 1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("d"):
            show_debug = not show_debug
            if show_debug:
                state.pop("last", None)    # pugsa ang full analysis aron naay masks nga ipakita
            else:
                close_analysis()
                grid = None
        elif key == ord("s"):
            os.makedirs(SCREENSHOT_DIR, exist_ok=True)
            path = os.path.join(SCREENSHOT_DIR, datetime.now().strftime("smartpark_%Y%m%d_%H%M%S.png"))
            cv2.imwrite(path, out)
            print(f"Saved: {path} (frame {raw_frame})")
        elif key == ord("-"):                  # paghimo og mas gamay ang display
            disp_scale = max(0.2, disp_scale * 0.9)
        elif key == ord("=") or key == ord("+"):   # paghimo og mas dako ang display
            disp_scale = min(2.0, disp_scale * 1.1)
        elif key == ord("l"):
            # draft labels gikan sa kasamtangan nga resulta; i-CHECK ug ayuha ang sayop nga mano-mano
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