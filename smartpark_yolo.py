"""
smartpark_yolo.py - SmartPark Final: YOLOv8 car detection + parking slot occupancy
CSC 126 - Computer Vision Final Project

What this does:
    The midterm decided "occupied or vacant" with a hand-made texture score (Sobel detail).
    For the final we trained a YOLOv8 model to find the cars themselves. This script runs
    that model on our own drone footage, then drops every detected car into the parking
    slots we already defined in spaces.json:

        car center inside a slot polygon  ->  that slot is occupied

    It reuses the stabilizer and dashboard from smartpark.py, so the slots stay on the
    painted lines even when the drone drifts.

Run:
    # live view on a video (press q to quit, s to save a screenshot, SPACE to pause)
    python smartpark_yolo.py --weights best.pt --source DJI_0012.mp4

    # one image, saved with boxes drawn
    python smartpark_yolo.py --weights best.pt --source frame.jpg --save outputs/pred.jpg

    # save the annotated video instead of (or as well as) showing it
    python smartpark_yolo.py --weights best.pt --source sample_inputs/lot_sample.mp4 --save outputs/pred.mp4 --no-show

    # score occupancy against our hand labels and compare with the midterm detail rule
    python smartpark_yolo.py --weights best.pt --source DJI_0012.mp4 --labels labels.json \\
        --eval-frames 100 200 300 400 500 532 --baseline-ids 26 43

Keys (live view):  q / ESC quit   SPACE pause   s screenshot   - / = resize window
"""

import argparse
import json
import os
import re
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

import smartpark as sp   # midterm code: stabilizer, slot loading, dashboard, detail rule

BOX_COLOR = (255, 200, 0)    # cyan-ish boxes for detected cars (BGR)
MISS_COLOR = (255, 0, 255)   # magenta outline for slots we got wrong in --eval-frames


# ---------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------
def load_model(weights):
    """Load the trained YOLOv8 weights (best.pt). Imported here so --help works without torch."""
    from ultralytics import YOLO
    return YOLO(weights)


def car_class_ids(model, all_classes=False):
    """
    Which class ids count as a car. Our dataset has one class ('car'), but this also works
    with other weights, e.g. the COCO yolov8s.pt where 'car' is class 2.
    """
    if all_classes:
        return None
    # whole-word match, so 'car' / 'Car' / 'cars' count but 'carrot' doesn't
    ids = [i for i, name in model.names.items() if re.fullmatch(r"cars?", str(name).strip().lower())]
    return ids or None


def detect(model, frame, imgsz, conf, max_det, classes):
    """
    Run YOLOv8 on one frame.
    Returns (boxes, speed): boxes is an (N, 5) array of x1, y1, x2, y2, confidence in frame
    pixels, and speed is Ultralytics' timing dict in milliseconds.
    """
    res = model.predict(frame, imgsz=imgsz, conf=conf, max_det=max_det,
                        classes=classes, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        return np.zeros((0, 5), np.float32), res.speed
    xyxy = res.boxes.xyxy.cpu().numpy()
    scores = res.boxes.conf.cpu().numpy()[:, None]
    return np.hstack([xyxy, scores]).astype(np.float32), res.speed


# ---------------------------------------------------------------
# SLOTS
# ---------------------------------------------------------------
def build_slot_map(spaces, shape):
    """
    Paint every slot polygon into one image, using the slot id as the pixel value.
    Then "which slot is this car in?" is just one pixel lookup instead of 286 polygon tests.
    0 means "not inside any slot".
    """
    slot_map = np.zeros(shape[:2], np.uint16)
    for sid, poly in spaces.items():
        cv2.fillPoly(slot_map, [poly.astype(np.int32)], int(sid))
    return slot_map


def occupancy_from_boxes(boxes, slot_map, spaces):
    """
    A slot is occupied if at least one detected car has its center inside it.
    Returns (status {id: bool}, cars_in_slots, cars_outside) so we can explain cars that
    are driving in the lane or parked off the grid.
    """
    status = {sid: False for sid in spaces}
    h, w = slot_map.shape
    inside = outside = 0
    for x1, y1, x2, y2, _ in boxes:
        cx = int(np.clip((x1 + x2) / 2, 0, w - 1))
        cy = int(np.clip((y1 + y2) / 2, 0, h - 1))
        sid = int(slot_map[cy, cx])
        if sid:
            status[sid] = True
            inside += 1
        else:
            outside += 1
    return status, inside, outside


# ---------------------------------------------------------------
# DRAWING
# ---------------------------------------------------------------
def draw_boxes(frame, boxes, show_conf=True):
    """Draw each detected car with its confidence score."""
    for x1, y1, x2, y2, c in boxes:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, BOX_COLOR, 1)
        if show_conf:
            cv2.putText(frame, f"{c:.2f}", (p1[0], max(p1[1] - 3, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, BOX_COLOR, 1)
    return frame


def draw_info(frame, n_cars, outside, infer_ms, frame_no):
    """Extra lines under the midterm dashboard: car count and model speed."""
    lines = [f"Cars detected: {n_cars} ({outside} outside slots)",
             f"YOLO inference: {infer_ms:.0f} ms",
             f"Frame: {frame_no}"]
    y = 168
    for text in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, sp.WHITE, 1)
        y += 20
    return frame


def render(frame, spaces, status, boxes, locked, outside, infer_ms, frame_no, show_conf):
    """Slots (red/green) + car boxes + dashboard, all on one frame."""
    out = sp.draw_spaces(frame, spaces, status)
    out = draw_boxes(out, boxes, show_conf)
    out = sp.draw_dashboard(out, len(spaces), sum(status.values()), locked)
    return draw_info(out, len(boxes), outside, infer_ms, frame_no)


# ---------------------------------------------------------------
# EVALUATION (YOLO vs midterm detail rule, same frames, same labels)
# ---------------------------------------------------------------
def score(status, truth):
    """Accuracy, false positives (empty but red), false negatives (car but green), wrong ids."""
    wrong = [sid for sid in truth if status[sid] != truth[sid]]
    fp = sum(1 for sid in wrong if not truth[sid])
    fn = len(wrong) - fp
    return 1 - len(wrong) / len(truth), fp, fn, wrong


def run_eval(args, model, classes, spaces):
    """
    For each frame in --eval-frames: stabilize, run YOLO, and also run the midterm detail
    rule on the same frame. Print both against labels.json so the improvement (or not) is
    measured, not guessed.
    """
    with open(args.labels, "r", encoding="utf-8") as f:
        truth = {int(k): v.lower() == "occupied" for k, v in json.load(f).items() if int(k) in spaces}
    targets = sorted(set(args.eval_frames))

    cap = cv2.VideoCapture(args.source)
    ok, first = cap.read()
    if not ok:
        raise SystemExit(f"Can't open {args.source}")
    first = sp.resize_frame(first)
    stab = None if args.no_stabilize else sp.Stabilizer(first)
    slot_map = build_slot_map(spaces, first.shape)

    # midterm rule needs its references (asphalt color, baselines) from frame 1
    sp.DETAIL_T = args.detail
    state = {"asphalt": None}
    fresh = lambda: {s: {"edge": deque(maxlen=1), "foreign": deque(maxlen=1)} for s in spaces}
    sp.analyze_frame(first, spaces, fresh(), state, None, args.baseline_ids)

    os.makedirs(args.eval_dir, exist_ok=True)
    print(f"Labels: {len(truth)} slots | YOLO conf {args.conf}, imgsz {args.imgsz} | "
          f"detail rule threshold {args.detail}\n")
    print(f"{'Frame':<7}{'YOLO acc':>9}{'FP':>4}{'FN':>4}   {'Detail acc':>10}{'FP':>4}{'FN':>4}   cars  ms")
    rows = []
    mistakes = {}   # {frame: {"FP": [ids], "FN": [ids]}}, saved for the notebook's error crops
    idx, frame = 1, first
    while True:
        if idx in targets:
            f = frame if idx == 1 else sp.resize_frame(frame)
            locked = None
            if stab is not None and idx != 1:
                f, locked = stab.align(f)
            boxes, speed = detect(model, f, args.imgsz, args.conf, args.max_det, classes)
            y_status, inside, outside = occupancy_from_boxes(boxes, slot_map, spaces)
            d_status, _, _ = sp.analyze_detail_only(f, spaces, fresh(), state, args.baseline_ids)
            ya, yfp, yfn, ywrong = score(y_status, truth)
            da, dfp, dfn, _ = score(d_status, truth)
            rows.append((idx, ya, da))
            mistakes[idx] = {"FP": [s for s in ywrong if not truth[s]],
                             "FN": [s for s in ywrong if truth[s]]}
            print(f"{idx:<7}{ya:>8.1%}{yfp:>4}{yfn:>4}   {da:>9.1%}{dfp:>4}{dfn:>4}   "
                  f"{len(boxes):>4} {speed['inference']:>4.0f}")
            # save the frame with the YOLO mistakes outlined, for the video / documentation
            out = render(f, spaces, y_status, boxes, locked, outside, speed["inference"], idx, False)
            for sid in ywrong:
                poly = spaces[sid].astype(np.int32)
                cv2.polylines(out, [poly], True, MISS_COLOR, 3)
                cx, cy = poly.mean(axis=0).astype(int)
                cv2.putText(out, "FN" if truth[sid] else "FP", (cx - 10, cy - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, MISS_COLOR, 2)
            cv2.imwrite(os.path.join(args.eval_dir, f"yolo_frame_{idx:05d}.jpg"), out)
        if idx >= targets[-1]:
            break
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
    cap.release()

    skipped = sorted(set(targets) - {r[0] for r in rows})
    if skipped:
        print(f"Skipped {skipped}: the video ended at frame {idx}")
    if not rows:
        raise SystemExit("No frames were evaluated (video shorter than --eval-frames?).")
    ya = np.mean([r[1] for r in rows]); da = np.mean([r[2] for r in rows])
    print(f"\nAverage over {len(rows)} frames:  YOLO {ya:.1%}   |   midterm detail rule {da:.1%}")
    with open(os.path.join(args.eval_dir, "wrong_slots.json"), "w", encoding="utf-8") as fh:
        json.dump(mistakes, fh, indent=1)
    print(f"Annotated frames saved to {args.eval_dir}/ (magenta = wrong slot), "
          f"wrong slot ids in {args.eval_dir}/wrong_slots.json")


# ---------------------------------------------------------------
# LIVE / SAVE
# ---------------------------------------------------------------
def run_live(args, model, classes, spaces):
    """Play the video (or one image) with detections and occupancy drawn on top."""
    image_mode = sp.is_image(args.source)
    cap = None
    if image_mode:
        first = cv2.imread(args.source)
        if first is None:
            raise SystemExit(f"Can't open {args.source}")
    else:
        cap = cv2.VideoCapture(args.source)
        ok, first = cap.read()
        if not ok:
            raise SystemExit(f"Can't open {args.source}")
    first = sp.resize_frame(first)
    stab = None if (image_mode or args.no_stabilize) else sp.Stabilizer(first)
    slot_map = build_slot_map(spaces, first.shape)

    writer = None
    if args.save and not image_mode:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        fps = (cap.get(cv2.CAP_PROP_FPS) or 25) / max(args.speed, 1)
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (first.shape[1], first.shape[0]))
        if not writer.isOpened():
            raise SystemExit(f"Can't write video to {args.save} (use a .mp4 or .avi name)")

    show = not args.no_show
    disp_scale, paused, frame_no = None, False, 0
    frame, boxes, infer_ms, out = first, np.zeros((0, 5), np.float32), 0.0, None
    while True:
        if not paused:
            if frame_no > 0:
                if image_mode:
                    break
                for _ in range(max(args.speed, 1) - 1):
                    cap.grab()
                ok, frame = cap.read()
                if not ok:
                    break
                frame = sp.resize_frame(frame)
            frame_no += 1
            raw_no = (frame_no - 1) * max(args.speed, 1) + 1   # frame number in the source video
            locked = None
            if stab is not None and frame_no > 1:
                frame, locked = stab.align(frame)
            # YOLO is the slow part on a CPU, so it can run every Nth frame
            if (frame_no - 1) % max(args.detect_every, 1) == 0:
                t = time.time()
                boxes, speed = detect(model, frame, args.imgsz, args.conf, args.max_det, classes)
                infer_ms = speed.get("inference", (time.time() - t) * 1000)
            status, _, outside = occupancy_from_boxes(boxes, slot_map, spaces)
            out = render(frame, spaces, status, boxes, locked, outside, infer_ms, raw_no, args.show_conf)
            if writer is not None:
                writer.write(out)
            if image_mode and args.save:
                os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
                cv2.imwrite(args.save, out)
                print(f"Saved {args.save}: {len(boxes)} cars, {sum(status.values())}/{len(spaces)} slots occupied")

        if not show:
            if image_mode:
                break
            continue
        if disp_scale is None:
            disp_scale = sp.fit_scale(out.shape[1], out.shape[0], args.scale)
            cv2.namedWindow("SmartPark YOLO")
            cv2.moveWindow("SmartPark YOLO", 0, 0)
        cv2.imshow("SmartPark YOLO", sp.to_display(out, disp_scale))
        key = cv2.waitKey(0 if image_mode else 1) & 0xFF
        if key in (ord("q"), 27) or image_mode:
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("s"):
            os.makedirs("outputs", exist_ok=True)
            path = os.path.join("outputs", datetime.now().strftime("yolo_%Y%m%d_%H%M%S.png"))
            cv2.imwrite(path, out)
            print(f"Saved {path} (frame {raw_no})")
        elif key == ord("-"):
            disp_scale = max(0.2, disp_scale * 0.9)
        elif key in (ord("="), ord("+")):
            disp_scale = min(2.0, disp_scale * 1.1)

    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved video {args.save} ({frame_no} frames)")
    cv2.destroyAllWindows()


def parse_args():
    p = argparse.ArgumentParser(description="SmartPark Final - YOLOv8 occupancy")
    p.add_argument("--weights", required=True, help="trained weights, usually best.pt")
    p.add_argument("--source", required=True, help="video or image to test on")
    p.add_argument("--spaces", default="spaces.json")
    p.add_argument("--imgsz", type=int, default=1280,
                   help="inference size; the training notebook prints the one that matches our car size")
    p.add_argument("--conf", type=float, default=0.25, help="minimum confidence to keep a box")
    p.add_argument("--max-det", type=int, default=1000,
                   help="max boxes per frame (Ultralytics default 300 is too low for this lot)")
    p.add_argument("--all-classes", action="store_true", help="keep every class, not only 'car'")
    p.add_argument("--detect-every", type=int, default=1, help="run YOLO every N frames (speed)")
    p.add_argument("--speed", type=int, default=1, help="skip frames: 2 = every 2nd frame")
    p.add_argument("--save", default=None, help="save the annotated image/video here")
    p.add_argument("--no-show", action="store_true", help="don't open a window (Colab)")
    p.add_argument("--show-conf", action="store_true", help="print the confidence on every box")
    p.add_argument("--scale", type=float, default=None, help="display window scale")
    p.add_argument("--no-stabilize", action="store_true")
    # evaluation
    p.add_argument("--labels", default=None, help="labels.json for --eval-frames")
    p.add_argument("--eval-frames", type=int, nargs="+", default=None)
    p.add_argument("--eval-dir", default="eval_yolo")
    p.add_argument("--detail", type=float, default=0.18, help="midterm detail threshold, for the comparison")
    p.add_argument("--baseline-ids", type=int, nargs="+", default=None, help="midterm baselines, e.g. 26 43")
    return p.parse_args()


def main():
    args = parse_args()
    spaces, sp.FRAME_WIDTH = sp.load_spaces(args.spaces)
    model = load_model(args.weights)
    classes = car_class_ids(model, args.all_classes)
    print(f"Model has {len(model.names)} classes | counting as car:",
          "all" if classes is None else [model.names[i] for i in classes])
    if args.eval_frames:
        if not args.labels:
            raise SystemExit("--eval-frames needs --labels labels.json")
        run_eval(args, model, classes, spaces)
    else:
        run_live(args, model, classes, spaces)


if __name__ == "__main__":
    main()
