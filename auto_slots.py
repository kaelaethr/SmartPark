"""
auto_slots.py - find parking slots automatically from the painted white lines.

Idea: a lot's slots come in double rows. Each double row has one long painted
center line, and short divider lines cross it at a regular spacing. We
  1. keep only thin, bright, colourless pixels (the paint),
  2. find the long horizontal center lines,
  3. along each center line, look for the repeating divider pattern above and below it
     (the spacing repeats, so dividers hidden under parked cars can be filled in),
  4. turn every pair of neighbouring dividers into a 4-corner slot polygon.
The output uses the same format as select_spaces.py (spaces.json), so smartpark.py
and smartpark_yolo.py can use it directly.

Usage:
  python auto_slots.py --source frame.jpg --out spaces_auto.json
  python auto_slots.py --source video.mp4 --frame 1 --compare spaces.json --show
"""
import argparse
import json

import cv2
import numpy as np


# ---------- 1. paint mask ----------

def paint_mask(frame, tophat_k=15, min_contrast=40, max_sat=60):
    """Thin bright lines that are not coloured: white paint on asphalt."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1]
    # top-hat keeps bright things THINNER than the kernel (lines), and drops big bright blobs (car roofs)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tophat_k, tophat_k)))
    return ((tophat > min_contrast) & (sat < max_sat)).astype(np.uint8) * 255


# ---------- 2. center lines ----------

def center_lines(mask, min_len=150, max_break=70):
    """Long horizontal painted lines, merged into one (slope, intercept, x0, x1) per row."""
    horiz = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 1)))
    segs = cv2.HoughLinesP(horiz, 1, np.pi / 720, threshold=80, minLineLength=200, maxLineGap=40)
    if segs is None:
        return []
    segs = [s for s in segs.reshape(-1, 4) if abs(s[3] - s[1]) < 0.05 * abs(s[2] - s[0]) + 2]
    # group segments that lie on the same line (same y where they overlap)
    groups = []
    for x1, y1, x2, y2 in sorted(segs, key=lambda s: (s[1] + s[3]) / 2):
        for g in groups:
            a, b = g['fit']
            if abs(a * x1 + b - y1) < 8 and abs(a * x2 + b - y2) < 8:
                g['pts'] += [(x1, y1), (x2, y2)]
                g['fit'] = np.polyfit(*zip(*g['pts']), 1)
                break
        else:
            pts = [(x1, y1), (x2, y2)]
            groups.append({'pts': pts, 'fit': np.polyfit(*zip(*pts), 1)})
    lines = []
    ys, xs_all = np.nonzero(horiz)
    for g in groups:
        a, b = g['fit']
        # pixels of the paint that lie on this line
        on = np.abs(ys - (a * xs_all + b)) <= 4
        px, py = xs_all[on], ys[on]
        if len(px) == 0:
            continue
        cols = np.unique(px)
        # split where the line is missing for a long stretch (the aisle between two blocks)
        breaks = np.nonzero(np.diff(cols) > max_break)[0]
        for part in np.split(cols, breaks + 1):
            x0, x1 = part[0], part[-1]
            if x1 - x0 < min_len:
                continue
            sel = (px >= x0) & (px <= x1)
            a2, b2 = np.polyfit(px[sel], py[sel], 1)
            lines.append((a2, b2, x0, x1))
    # drop a line that runs right next to a longer one (the same paint found twice)
    lines.sort(key=lambda l: -(l[3] - l[2]))
    kept = []
    for a2, b2, x0, x1 in lines:
        dup = False
        for a3, b3, u0, u1 in kept:
            lo_, hi_ = max(x0, u0), min(x1, u1)
            if hi_ > lo_ and abs((a2 - a3) * (lo_ + hi_) / 2 + b2 - b3) < 20:
                dup = True
                break
        if not dup:
            kept.append((a2, b2, x0, x1))
    return kept


# ---------- 3. dividers along one side of a center line ----------

def strip_along(mask, a, b, x0, x1, side, depth):
    """Straighten the band next to the line: row k = k px above (side=-1) or below (side=+1) it."""
    xs = np.arange(x0, x1, dtype=np.float32)
    ks = np.arange(3, depth, dtype=np.float32)
    map_x = np.tile(xs, (len(ks), 1))
    map_y = ((a * map_x + b) + side * ks[:, None]).astype(np.float32)   # remap needs float32 maps
    return cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderValue=0) > 0


def find_dividers(vert, a, b, x0, x1, side, depth=110, min_gap=30, max_gap=50):
    """x positions of the dividers on one side of a center line, plus how deep the slots are."""
    pad = 30
    lo, hi = max(int(x0) - pad, 0), min(int(x1) + pad, vert.shape[1])
    strip = strip_along(vert, a, b, lo, hi, side, depth)
    if strip.shape[1] < 3 * max_gap:
        return [], 0
    def thin_line_score(band):
        band = cv2.dilate(band.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0   # allow slightly tilted lines
        painted = band.mean(axis=0)                  # how much of each column is painted
        # A divider is a THIN line: painted here, but not 6 px to either side. Car bodies and car
        # edges are wide, so they score low. This stops the walk from locking onto a car.
        side_l = np.concatenate([np.zeros(6), painted[:-6]])
        side_r = np.concatenate([painted[6:], np.zeros(6)])
        return np.clip(painted - np.maximum(side_l, side_r), 0, 1)

    # the band right next to the line is least blocked by cars
    score = thin_line_score(strip[:35])
    # In most lots the dividers continue straight across the center line, so where a car hides a
    # divider on this side, the same divider is often visible on the other side: use it as a hint.
    other = thin_line_score(strip_along(vert, a, b, lo, hi, -side, 38)[:35])
    score = np.maximum(score, 0.8 * other)

    # a) spacing + offset: slide a comb of evenly spaced teeth along the row, keep the best fit
    xs_idx = np.arange(len(score))
    best = (0, None, None)
    for g in np.arange(min_gap, max_gap, 0.25):
        for p in np.arange(0, g, 1.0):
            teeth = np.round(np.arange(p, len(score) - 1, g)).astype(int)
            v = score[teeth].mean()
            if v > best[0]:
                best = (v, g, p)
    fit, gap, phase = best
    if gap is None or fit < 0.2:
        return [], 0

    # b) refine: snap each comb tooth to the paint where a divider is visible, then fit a straight
    #    line n -> x through the visible ones (this follows a slight change in slot width across the
    #    frame), and put the hidden dividers (under cars) where that line says they should be.
    n = np.arange(int(np.ceil((len(score) - 1 - phase) / gap)))
    pred = phase + n * gap
    snapped, vis = pred.copy(), np.zeros(len(n), bool)
    for i, x in enumerate(pred):
        i0, i1 = int(max(x - 0.2 * gap, 0)), int(min(x + 0.2 * gap + 1, len(score)))
        if i1 > i0:
            j = i0 + int(np.argmax(score[i0:i1]))
            if score[j] >= 0.4:
                snapped[i], vis[i] = j, True
    if vis.sum() < 3:
        return [], 0
    keep = vis.copy()
    for _ in range(3):                                # robust fit: drop visible teeth that disagree
        k, c = np.polyfit(n[keep], snapped[keep], 1)
        resid = np.abs(snapped - (k * n + c))
        keep = vis & (resid < 0.12 * gap)
        if keep.sum() < 3:
            keep = vis
            break
    model = k * n + c
    xs = list(np.where(keep, snapped, model))
    seen_flags = list(keep)
    order = np.argsort(xs)
    xs, seen_flags = np.array(xs)[order] + lo, np.array(seen_flags)[order]
    # stay inside this block of slots; the painted center line can stop short of the end divider,
    # so a divider just past its end is kept too, but only when it is actually visible
    inside = (xs >= x0 - 0.5 * gap) & (xs <= x1 + 0.5 * gap)
    end_ok = seen_flags & (xs >= x0 - 1.3 * gap) & (xs <= x1 + 1.3 * gap)
    xs = xs[inside | end_ok]

    # slot depth: how far the visible dividers reach from the center line
    cols = [int(round(x - lo)) for x in xs if score[int(round(x - lo))] >= 0.4]
    if not cols:
        return [], 0
    wide = cv2.dilate(strip.astype(np.uint8), np.ones((1, 3), np.uint8)) > 0
    reach = wide[:, cols].mean(axis=1)
    on = np.nonzero(reach > 0.35)[0]
    depth_px = 3 + int(on.max()) if len(on) else 0
    return list(xs), depth_px


# ---------- 4. slots ----------

def poly_mask(shape, p):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.int32(p)], 1)
    return m > 0


def build_slots(frame, depth=110, max_colourful=0.08):
    mask = paint_mask(frame)
    vert = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15)))
    rows = []
    for a, b, x0, x1 in center_lines(mask):
        for side in (-1, 1):
            xs, d = find_dividers(vert, a, b, x0, x1, side, depth)
            if len(xs) >= 3:
                rows.append((a, b, side, xs, d))
    # Slot length is about the same everywhere in the lot. Parked cars hide the far end of the
    # dividers, so a row's own measurement can come out short: use the lot-wide value then.
    good = [d for *_, d in rows if d >= 55]
    lot_depth = float(np.median(good)) if good else 75.0
    sat = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 1]
    slots = []
    for a, b, side, xs, d in rows:
        d = d if d >= 0.85 * lot_depth else lot_depth
        row = []
        for xa, xb in zip(xs[:-1], xs[1:]):
            ya, yb = a * xa + b, a * xb + b
            p = [[xa, ya], [xb, yb], [xb, yb + side * d], [xa, ya + side * d]]
            if side < 0:                              # keep corners clockwise from top-left
                p = [p[3], p[2], p[1], p[0]]
            row.append([[round(float(u), 1), round(float(v), 1)] for u, v in p])
        # Slots sit on gray asphalt. A "row" found on a brick wall, a roof or grass has many
        # strongly coloured pixels, so drop rows whose typical slot has more than a few. The
        # median over the whole row means one red car in a real row doesn't get it thrown out.
        colourful = [float((sat[poly_mask(sat.shape, p)] > 70).mean()) for p in row]
        if row and np.median(colourful) <= max_colourful:
            slots += row
    # the same slot found twice (two lines detected for one row): keep the first one
    kept = []
    for p in slots:
        c = np.mean(p, axis=0)
        if all(np.linalg.norm(c - np.mean(q, axis=0)) > 15 for q in kept):
            kept.append(p)
    slots = kept
    # drop slots cut off by the edge of the frame (only part of the slot is visible)
    h, w = frame.shape[:2]
    slots = [p for p in slots if all(-5 <= u <= w + 5 and -5 <= v <= h + 5 for u, v in p)]
    slots.sort(key=lambda p: (round(p[0][1] / 50), p[0][0]))
    return slots, mask


# ---------- scoring against hand-drawn slots ----------

def iou(p, q, shape):
    a = np.zeros(shape, np.uint8); b = np.zeros(shape, np.uint8)
    cv2.fillPoly(a, [np.int32(p)], 1); cv2.fillPoly(b, [np.int32(q)], 1)
    inter = np.logical_and(a, b).sum(); union = np.logical_or(a, b).sum()
    return inter / union if union else 0.0


def compare(auto, hand, shape, thr=0.5):
    """For every hand-drawn slot: the best-overlapping auto slot. Returns matches and stats."""
    # only compare nearby polygons (by center distance) to keep it fast
    ac = np.array([np.mean(p, axis=0) for p in auto]) if auto else np.zeros((0, 2))
    best = {}
    for sid, hp in hand.items():
        hc = np.mean(hp, axis=0)
        near = np.nonzero(np.linalg.norm(ac - hc, axis=1) < 60)[0] if len(ac) else []
        scores = [(iou(hp, auto[j], shape), j) for j in near]
        best[sid] = max(scores) if scores else (0.0, None)
    matched = {sid: j for sid, (s, j) in best.items() if s >= thr}
    used = set(matched.values())
    # auto slots that overlap a hand-drawn slot area but didn't match one
    in_area = [j for j in range(len(auto)) if any(
        np.linalg.norm(ac[j] - np.mean(hp, axis=0)) < 25 for hp in hand.values())]
    wrong = [j for j in in_area if j not in used]
    mean_iou = float(np.mean([best[s][0] for s in matched])) if matched else 0.0
    return matched, wrong, mean_iou


def draw(frame, auto, hand=None, matched=None):
    out = frame.copy()
    if hand:
        for sid, hp in hand.items():
            col = (0, 200, 0) if matched and sid in matched else (0, 0, 255)
            cv2.polylines(out, [np.int32(hp)], True, col, 2)
    for p in auto:
        cv2.polylines(out, [np.int32(p)], True, (255, 200, 0), 1)
    return out


def main():
    ap = argparse.ArgumentParser(description='Find parking slots from the painted lines.')
    ap.add_argument('--source', required=True, help='image or video')
    ap.add_argument('--frame', type=int, default=1, help='frame number to use from a video (1 = first)')
    ap.add_argument('--out', default='spaces_auto.json', help='where to save the found slots')
    ap.add_argument('--compare', help='hand-drawn spaces.json to score against')
    ap.add_argument('--save-img', default='auto_slots.jpg', help='picture of the result')
    ap.add_argument('--show', action='store_true', help='open a window with the result')
    args = ap.parse_args()

    frame = cv2.imread(args.source)
    if frame is None:
        cap = cv2.VideoCapture(args.source)
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame - 1)
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"Can't read {args.source}")

    slots, _ = build_slots(frame)
    h, w = frame.shape[:2]
    json.dump({'frame_width': w, 'frame_height': h,
               'spaces': {str(i + 1): p for i, p in enumerate(slots)}}, open(args.out, 'w'), indent=1)
    print(f'Found {len(slots)} slots -> {args.out}')

    hand = matched = None
    if args.compare:
        data = json.load(open(args.compare))
        hand = data['spaces']
        matched, wrong, mean_iou = compare(slots, hand, (h, w))
        print(f'Hand-drawn slots found: {len(matched)}/{len(hand)} ({100 * len(matched) / len(hand):.1f}%), '
              f'mean overlap (IoU) {mean_iou:.2f}')
        print(f'Auto slots inside the hand-drawn area that match nothing: {len(wrong)}')
        print(f'Auto slots outside the hand-drawn area (slots we never drew): '
              f'{len(slots) - len(set(matched.values())) - len(wrong)}')
        missed = sorted((s for s in hand if s not in matched), key=int)
        print('Missed hand-drawn slots:', missed)
    out = draw(frame, slots, hand, matched)
    cv2.imwrite(args.save_img, out)
    print(f'Picture saved to {args.save_img}'
          + (' (green = hand slot found, red = missed, cyan = auto slots)' if hand else ''))
    if args.show:
        cv2.imshow('auto slots', out); cv2.waitKey(0)


if __name__ == '__main__':
    main()
