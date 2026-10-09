"""
select_spaces.py - Tool para i-define ang mga parking spaces
(usa ra ka higayon kada camera view).

Unsaon:
    python select_spaces.py --source sample_inputs/lot.jpg

    - Left click sa 4 ka kanto sa usa ka parking space (bisan unsa nga order).
    - Human sa 4th click, awtomatiko na mahimo ang space ug mo-increment ang ID.
    - u = undo (tangtangon ang last space)
    - s = save ngadto sa spaces.json
    - q = gawas
"""

import argparse
import json

import cv2
import numpy as np

from smartpark import order_points, read_first_frame

GREEN = (0, 200, 0)
YELLOW = (0, 220, 255)
WHITE = (255, 255, 255)

# state: gi-share sa mouse callback ug sa main loop
spaces = []        # list sa 4x2 arrays (nahuman na nga spaces)
current = []       # mga click para sa space nga gi-define karon


def on_mouse(event, x, y, flags, param):
    """Matag left click, idugang ang punto. Kung 4 na, himoon nga space."""
    if event == cv2.EVENT_LBUTTONDOWN:
        current.append((x, y))
        if len(current) == 4:
            spaces.append(order_points(current))
            current.clear()


def draw(base):
    """Ipakita ang mga spaces nga na-define na ug ang mga click karon."""
    img = base.copy()
    for i, poly in enumerate(spaces, start=1):
        pts = poly.astype(np.int32)
        cv2.polylines(img, [pts], True, GREEN, 2)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(img, str(i), (cx - 8, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 2)
    for p in current:
        cv2.circle(img, p, 4, YELLOW, -1)
    cv2.putText(img, f"Spaces: {len(spaces)} | s=save u=undo q=quit",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, YELLOW, 2)
    return img


def save(path, size):
    """I-save ang spaces ngadto sa JSON (id -> 4 ka punto)."""
    data = {"frame_width": size[0], "frame_height": size[1],
            "spaces": {str(i): poly.tolist() for i, poly in enumerate(spaces, start=1)}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Na-save ang {len(spaces)} ka spaces sa {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", default="spaces.json")
    args = parser.parse_args()

    frame = read_first_frame(args.source)
    if frame is None:
        print("Dili ma-open ang source:", args.source)
        return

    cv2.namedWindow("Select Spaces")
    cv2.setMouseCallback("Select Spaces", on_mouse)

    while True:
        cv2.imshow("Select Spaces", draw(frame))
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u"):
            if current:
                current.pop()
            elif spaces:
                spaces.pop()
        elif key == ord("s"):
            save(args.out, (frame.shape[1], frame.shape[0]))
        elif key in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
