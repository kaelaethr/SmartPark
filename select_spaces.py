"""
select_spaces.py - Tool para i-define ang mga parking spaces
(usa ra ka higayon kada camera view).

Kung naa na ang spaces.json, i-LOAD na kini ug dugangan lang (APPEND).
Ang daan nga spaces dili mawala ug dili mausab ang ilang ID.

Unsaon:
    python select_spaces.py --source sample_inputs/lot.mp4
    python select_spaces.py --source sample_inputs/lot.mp4 --fresh     (sugod pag-usab, wala'y daan)

    - Left click sa 4 ka kanto sa usa ka parking space (bisan unsa nga order).
    - Human sa 4th click, awtomatiko na mahimo ang space ug mo-increment ang ID.
    - u = undo (mga bag-ong gidugang ra sa kini nga session ang matangtang)
    - s = save ngadto sa spaces.json (naay spaces.json.bak nga backup sa daan)
    - q = gawas
"""

import argparse
import json
import os
import shutil

import cv2
import numpy as np

import smartpark as sp
from smartpark import order_points, read_first_frame, fit_scale, to_display

BLUE = (255, 150, 0)      # daan nga spaces
GREEN = (0, 200, 0)       # bag-ong gidugang
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)

# state: gi-share sa mouse callback ug sa main loop
spaces = {}        # {id: 4x2 array} -- tanang spaces (daan + bag-o)
new_ids = []       # mga ID nga gidugang sa kini nga session (ang pwede ma-undo)
current = []       # mga click para sa space nga gi-define karon
status = {"dirty": False, "backed_up": False, "warned": False}
view = {"scale": 1.0}   # display scale; ang mouse coordinates i-balik sa tinuod nga gidak-on


def load_existing(path):
    """Basaha ang daan nga spaces.json. Mo-return og (spaces dict, frame_width)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    loaded = {int(k): order_points(v) for k, v in data["spaces"].items()}
    return loaded, int(data.get("frame_width", sp.FRAME_WIDTH))


def next_id():
    """Sunod nga ID = pinakataas nga ID + 1 (dili ma-duplicate ang daan)."""
    return max(spaces) + 1 if spaces else 1


def on_mouse(event, x, y, flags, param):
    """Matag left click, idugang ang punto. Kung 4 na, himoon nga space."""
    if event == cv2.EVENT_LBUTTONDOWN:
        # ang click naa sa display coordinates; i-balik sa full-size (÷ scale)
        current.append((x / view["scale"], y / view["scale"]))
        if len(current) == 4:
            sid = next_id()
            spaces[sid] = order_points(current)
            new_ids.append(sid)
            current.clear()
            status["dirty"] = True


def draw(base):
    """Ipakita ang daan (asul) ug bag-ong (berde) nga spaces, ug ang mga click karon."""
    img = base.copy()
    for sid, poly in spaces.items():
        color = GREEN if sid in new_ids else BLUE
        pts = poly.astype(np.int32)
        cv2.polylines(img, [pts], True, color, 2)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(img, str(sid), (cx - 8, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 2)
    for p in current:
        cv2.circle(img, (int(p[0]), int(p[1])), 4, YELLOW, -1)
    cv2.putText(img, f"Spaces: {len(spaces)} (bag-o: {len(new_ids)}) | s=save u=undo q=quit",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, YELLOW, 2)
    return img


def save(path, size):
    """I-save ang tanang spaces ngadto sa JSON (id -> 4 ka punto). Mo-backup sa daan una."""
    if os.path.exists(path) and not status["backed_up"]:
        shutil.copy(path, path + ".bak")
        status["backed_up"] = True
    data = {"frame_width": size[0], "frame_height": size[1],
            "spaces": {str(sid): spaces[sid].tolist() for sid in sorted(spaces)}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    status["dirty"] = False
    print(f"Na-save ang {len(spaces)} ka spaces sa {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", default="spaces.json")
    parser.add_argument("--scale", type=float, default=None,
                        help="gidak-on sa display window (default: awtomatiko aron mohaum sa screen)")
    parser.add_argument("--fresh", action="store_true",
                        help="ayaw i-load ang daan nga spaces; sugod pag-usab")
    args = parser.parse_args()

    # kung naa nay daan nga file, i-load. Gamiton ang parehas nga frame width aron motakdo ang coordinates
    if os.path.exists(args.out) and not args.fresh:
        loaded, width = load_existing(args.out)
        spaces.update(loaded)
        sp.FRAME_WIDTH = width
        print(f"Na-load ang {len(loaded)} ka daan nga spaces gikan sa {args.out} (width {width}).")
        print("Ang mga bag-ong i-click madugang; dili mausab ang daan nga IDs.")

    frame = read_first_frame(args.source)
    if frame is None:
        print("Dili ma-open ang source:", args.source)
        return

    # i-fit ang window sa screen; ang saved coordinates full-size gihapon
    view["scale"] = fit_scale(frame.shape[1], frame.shape[0], args.scale)
    print(f"Display scale: {view['scale']:.2f}")
    cv2.namedWindow("Select Spaces")
    cv2.moveWindow("Select Spaces", 0, 0)
    cv2.setMouseCallback("Select Spaces", on_mouse)

    while True:
        cv2.imshow("Select Spaces", to_display(draw(frame), view["scale"]))
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u"):
            if current:
                current.pop()
            elif new_ids:                      # ang bag-o ra nga gidugang ang ma-undo
                spaces.pop(new_ids.pop())
                status["dirty"] = True
        elif key == ord("s"):
            save(args.out, (frame.shape[1], frame.shape[0]))
        elif key in (ord("q"), 27):
            if status["dirty"] and not status["warned"]:
                print("Naay wala pa na-save. Pindota ang 's' para i-save, o 'q' usab para gawas.")
                status["warned"] = True
                continue
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main() #532