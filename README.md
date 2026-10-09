# SmartPark

**A Computer Vision-Based Parking Space Occupancy Monitoring System Using Python and OpenCV**

CSC 126 (Computer Vision) Midterm Project, Caraga State University, College of Computing and Information Sciences.

**Team:** 
Khaiel Aldren A. Nasani
Daryle John Ruta
Kenly Godiz

---

## What is this?

SmartPark looks at a fixed-view parking lot (a photo or a recorded video, in our case drone footage) and tells you which spaces are taken and which are free. Each space gets a red (occupied) or green (vacant) overlay, and a dashboard in the corner shows the total number of spaces, how many are occupied, how many are vacant, and the occupancy percentage.

It's a prototype built with classical OpenCV only. No machine learning, no sensors, no license-plate reading.

## How it works

For every frame, and for every parking space we defined:

1. **Stabilize the frame** (video only). The drone drifts in the wind, so each frame is aligned back to the first frame using ORB feature matching and RANSAC.
2. **Warp the space.** The tilted parking slot is cut out with a perspective transform so every space becomes the same-size upright rectangle.
3. **Collect two kinds of evidence:**
   - **Edge ratio:** adaptive thresholding and morphology find edges and texture. Cars have a lot of them, plain asphalt doesn't.
   - **Foreign-color ratio:** pixels are compared to the asphalt color in Lab color space. This helps with dark or plain-roofed cars that don't have many edges. The asphalt color is estimated automatically from the spaces that look emptiest.
4. **Smooth and classify.** Scores are averaged over the last few frames so the overlay doesn't flicker. If either score passes its threshold, the space is **occupied**.

### CSC 126 laboratory topics used

| Topic | Where it's used |
|---|---|
| **a. Image Operations** | resizing, grayscale, Gaussian and median blur |
| **b. Image Segmentation** | adaptive thresholding, Lab color-distance thresholding, morphological open/close |
| **d. Image Analysis and Transformation** | perspective warp of each space, pixel-ratio analysis, polygon overlays |
| _extra_ | ORB feature matching + affine alignment to stabilize drone footage |

## Project structure

```
.
├── smartpark.py        # main program (monitor + dashboard + evaluation)
├── select_spaces.py    # click tool to define the parking spaces
├── make_demo.py        # makes a fake parking lot for testing (see note below)
├── requirements.txt
├── spaces.json         # saved parking-space polygons (made by select_spaces.py)
├── labels.json         # manually verified occupied/vacant labels (for evaluation)
├── sample_inputs/      # sample image/video
└── screenshots/        # output screenshots
```

## Setup

You need **Python 3.9 or newer**. No webcam needed, the program just reads image and video files.

```bash
# 1. clone the repo
git clone <repo-url>
cd <repo-folder>

# 2. (recommended) make a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. install the dependencies
pip install -r requirements.txt
```

## How to run

### Quick start (use the saved spaces)

If `spaces.json` is already in the repo and you're using the same video it was made for:

```bash
python smartpark.py --source sample_inputs/<video-name> --foreign 0.08 --delta 10 --speed 2
```

> Heads up: `spaces.json` is tied to the **first frame of one specific video** (and the frame width saved inside it). If you use a different video or a different camera position, you need to redo step 1 below.

### Full workflow with your own footage

**1. Define the parking spaces** (once per camera view)

```bash
python select_spaces.py --source sample_inputs/<video-name>
```

- Left-click the 4 corners of a space. Click the **ground area between the painted lines**, not the car.
- Do this for **every** space, occupied or vacant.
- `u` = undo, `s` = save to `spaces.json`, `q` = quit.
- Space IDs are numbered in the order you click them.

**2. Run the monitor**

```bash
python smartpark.py --source sample_inputs/<video-name>
```

**3. (Optional) Evaluate against manual labels**

Write a `labels.json` for the frame you'll test on:

```json
{ "1": "occupied", "2": "vacant", "3": "occupied" }
```

Then run with `--labels labels.json`. For an image it evaluates automatically. For a video, pause with `SPACE` on the frame you labeled and press `e`. You get TP / TN / FP / FN, accuracy, precision, recall, F1, and the list of wrong spaces. Every run is also appended to `evaluation_report.txt`.

(Occupied is the "positive" class, so a car the system misses counts as a false negative.)

### Keyboard controls (smartpark.py)

| Key | Action |
|---|---|
| `SPACE` | pause / resume |
| `d` | show / hide the **Space Analysis** window (shows `e` = edge ratio and `f` = foreign ratio per space) |
| `s` | save a screenshot to `outputs/` |
| `e` | evaluate the current frame (needs `--labels`) |
| `q` / `ESC` | quit |

### Command-line options (smartpark.py)

| Option | What it does |
|---|---|
| `--source` | image or video path (required) |
| `--spaces` | spaces file, default `spaces.json` |
| `--labels` | manual labels file for evaluation |
| `--threshold` | edge-ratio cutoff (default 0.12) |
| `--foreign` | foreign-color-ratio cutoff (default 0.40) |
| `--delta` | how different a pixel's color must be from the asphalt to count (default 14) |
| `--vacant-ids 21 22 23` | spaces you're sure are empty, used to estimate the asphalt color |
| `--baseline-ids 26 43` | spaces that are empty in the first frame but have a marking, stain or shadow, so they don't get flagged as occupied |
| `--speed 2` | play the video faster by processing every 2nd frame |
| `--no-stabilize` | turn off the drone drift correction |

## Tuning tips

1. Press `d` and look at the `e` / `f` numbers. Empty spaces should be close to 0, cars should be clearly higher.
2. Dark cars still showing as vacant? Lower `--foreign` (for example 0.08) or `--delta` (for example 10).
3. Empty spaces showing as occupied because of paint, stains or shadows? Use `--baseline-ids` for those spaces, or raise `--delta` / `--foreign`.
4. Spaces look too small or blurry? Raise `FRAME_WIDTH` at the top of `smartpark.py` and redo `select_spaces.py`.
5. Don't evaluate on the same frame you used for `--baseline-ids`. Those spaces are correct by construction there. Label a later frame instead.

## About `make_demo.py`

It draws a fake parking lot and writes `sample_inputs/lot_demo.jpg`, `spaces.json` and `labels.json`. Good for a quick test, but it **overwrites your `spaces.json` and `labels.json`**, so don't run it in a folder where you already have real ones.

## Results

<!-- Fill this in after the final evaluation run -->

| Frame / source | Spaces | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| _fill in_ | | | | | |

Screenshots are in `screenshots/`.

## Limitations

- Needs a **fixed camera view**. The stabilizer handles small drone drift, not big movements, zooming, or a different angle.
- Spaces are defined by hand, once per camera view.
- Dark or plain cars on dark asphalt are the hardest case, and the thresholds need tuning for each video's lighting.
- Shadows, wet patches, painted markings, and people or objects standing in a space can cause wrong results.
- Only occupied vs. vacant. It doesn't detect what kind of vehicle it is, or illegal parking.

## Possible improvements

- Detect the parking spaces automatically from the painted lines.
- Learn thresholds per space instead of using global ones.
- Add a trained detector (for example a small CNN or YOLO) and compare it with the classical method.
- Log occupancy over time and show it as a chart.
- Handle shadows and different times of day.
