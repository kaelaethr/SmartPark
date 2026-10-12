"""
make_demo.py - Mo-himo og SYNTHETIC nga parking lot image para i-test ang pipeline.
Mo-output: sample_inputs/lot_demo.jpg, spaces.json, labels.json

DILI ni ang gamiton sa tinuod nga demo. Gamit ni para ma-check nga mo-work ang code
sa wala pa ka-kuha og tinuod nga parking lot image/video.
"""

import json
import os

import cv2
import numpy as np

rng = np.random.default_rng(7)
W, H = 960, 540
img = np.full((H, W, 3), 95, np.uint8)
img = np.clip(img.astype(np.int16) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)

spaces, labels = {}, {}
sid = 1
for row_y in (60, 330):                   # duha ka row
    for col in range(8):
        x = 60 + col * 105
        poly = [[x, row_y], [x + 90, row_y], [x + 90, row_y + 150], [x, row_y + 150]]
        spaces[str(sid)] = poly
        # puti nga linya sa space
        cv2.rectangle(img, (x, row_y), (x + 90, row_y + 150), (230, 230, 230), 2)
        occupied = bool(rng.random() < 0.55)
        labels[str(sid)] = "occupied" if occupied else "vacant"
        if occupied:                       # drowing sa "sakyanan"
            color = tuple(int(c) for c in rng.integers(30, 220, 3))
            # body nga naay gradient + noise (ingon sa tinuod nga reflection/texture sa sakyanan)
            body = np.zeros((124, 66, 3), np.float32)
            body[:] = color
            body *= np.linspace(0.65, 1.15, 124)[:, None, None]
            body += rng.normal(0, 14, body.shape)
            img[row_y + 14:row_y + 138, x + 12:x + 78] = np.clip(body, 0, 255).astype(np.uint8)
            cv2.rectangle(img, (x + 20, row_y + 40), (x + 70, row_y + 70), (40, 40, 40), -1)   # windshield
            cv2.rectangle(img, (x + 20, row_y + 95), (x + 70, row_y + 120), (60, 60, 60), -1)  # rear window
            cv2.rectangle(img, (x + 12, row_y + 14), (x + 78, row_y + 138), (20, 20, 20), 1)
            cv2.rectangle(img, (x + 6, row_y + 30), (x + 12, row_y + 55), (15, 15, 15), -1)    # ligid
            cv2.rectangle(img, (x + 78, row_y + 30), (x + 84, row_y + 55), (15, 15, 15), -1)
        sid += 1

# PASIDAAN: i-overwrite ani ang spaces.json ug labels.json. Pangutan-on una ang user
# aron dili mawala ang tinuod nga gi-click nga spaces.
for risky in ("spaces.json", "labels.json"):
    if os.path.exists(risky):
        if input(f"I-overwrite ang imong {risky}? Mawala ang sulod niini. [y/N] ").strip().lower() != "y":
            raise SystemExit("Gi-kanselar. Padagana ni sa laing folder kung gusto nimo og demo data.")

os.makedirs("sample_inputs", exist_ok=True)
cv2.imwrite("sample_inputs/lot_demo.jpg", img)
with open("spaces.json", "w") as f:
    json.dump({"frame_width": W, "frame_height": H, "spaces": spaces}, f, indent=2)
with open("labels.json", "w") as f:
    json.dump(labels, f, indent=2)
print("Nahimo na: sample_inputs/lot_demo.jpg, spaces.json, labels.json")