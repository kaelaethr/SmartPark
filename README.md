# SmartPark

**A Computer Vision-Based Parking Space Occupancy Monitoring System Using Python and OpenCV**

CSC 126 (Computer Vision) Midterm and Final Project, Caraga State University, College of Computing and Information Sciences.

**Team:**  Khaiel Aldren A. Nasani, Daryle John Ruta, Kenly N. Godiz

---

## What is this?

SmartPark looks at a fixed-view parking lot (a photo or a recorded video, in our case drone footage) and tells you which spaces are taken and which are free. Each space gets a red (occupied) or green (vacant) overlay, and a dashboard in the corner shows the total number of spaces, how many are occupied, how many are vacant, and the occupancy percentage.

The **midterm** version (`smartpark.py`) is built with classical OpenCV only: no machine learning, no sensors, no license-plate reading. The **final** version (`smartpark_yolo.py`) keeps the same slots, stabilizer and dashboard but finds the cars with a trained **YOLOv8s** detector; see [Final project](#final-project-yolov8-csc-126-final-option-1).

## How it works

For every frame, and for every parking space we defined:

1. **Stabilize the frame** (video only). The drone drifts in the wind, so each frame is aligned back to the first frame using ORB feature matching and RANSAC.
2. **Warp the space.** The tilted parking slot is cut out with a perspective transform so every space becomes the same-size upright rectangle.
3. **Measure the detail score.** A Sobel gradient finds how sharply brightness changes inside the slot, and that is averaged and divided by the slot's mean brightness. A car has windows, panel gaps and body lines, so it scores high; asphalt is smooth and scores low, even when it is wet and dark. Dividing by brightness means a dark car is not penalized for being dark.
4. **Smooth and classify.** The score is averaged over the last few analyzed frames so the overlay doesn't flicker. Above the threshold (`--detail`), the space is **occupied**.

### The earlier approach, kept for comparison

Our first version classified on color and edges instead: an **edge ratio** from adaptive
thresholding and morphology, plus a **foreign-color ratio** comparing each pixel to the local
asphalt color in Lab space (estimated from the emptiest neighboring spaces, since wet and dry
patches differ across a big lot). It worked on 50 slots but broke at 286, because dark wet asphalt
and dark cars both read as "different from the surroundings". It is still in the code as
`--rule classic`, and the Results section below shows how far behind it scores.

### CSC 126 laboratory topics used

| Topic | Where it's used |
|---|---|
| **a. Image Operations** | resizing, grayscale, Gaussian and median blur |
| **b. Image Segmentation** | adaptive thresholding, Lab color-distance thresholding, morphological open/close (the `classic` rule) |
| **d. Image Analysis and Transformation** | perspective warp of each space, Sobel gradient analysis, polygon overlays |
| _extra_ | ORB feature matching + affine alignment to stabilize drone footage |

## Project structure

```
.
├── smartpark.py        # midterm program (monitor + dashboard + evaluation)
├── smartpark_yolo.py   # final: YOLOv8 inference + slot occupancy + comparison with the midterm rule
├── SmartPark_YOLOv8_Final.ipynb  # final: Colab training notebook (dataset, training, metrics, testing)
├── select_spaces.py    # click tool to define the parking spaces
├── tune.py             # finds the best thresholds using your labels.json
├── evaluate_frames.py  # tests the same labels.json on many frames (checks drift and lighting)
├── analyze_features.py # shows which image features separate occupied from vacant (for fixing wrong detections)
├── make_demo.py        # makes a fake parking lot for testing (see note below)
├── requirements.txt
├── spaces.json         # saved parking-space polygons (made by select_spaces.py)
├── labels.json         # manually verified occupied/vacant labels (for evaluation)
├── sample_inputs/      # sample image/video
└── screenshots/        # output screenshots
```

## Final project: YOLOv8 (CSC 126 Final, Option 1)

For the final we kept SmartPark and replaced the hand-made texture score with a trained **YOLOv8s**
car detector. The midterm code is still here and still runs; the final adds:

| File | What it is |
|---|---|
| `SmartPark_YOLOv8_Final.ipynb` | **Training code.** Colab notebook: Roboflow download, dataset exploration, YOLOv8s training, metrics and graphs, testing on our own footage |
| `smartpark_yolo.py` | **Inference / application code.** Runs `best.pt` on our drone video, puts each detected car into the midterm slots, and scores it against our labels next to the midterm rule |

**Dataset:** CARPK (Car Parking Lot Dataset), Roboflow Universe copy,
<https://universe.roboflow.com/cars-0vtjs/carpk-317fw>, license CC BY 4.0. 1,448 top-down drone images
of 4 parking lots. Original paper: Hsieh, Lin & Hsu, *Drone-based Object Counting by Spatially
Regularized Regional Proposal Networks*, ICCV 2017. Our test footage (`sample_inputs/lot_sample.mp4`)
is our own and was never used for training.

**Run the final on a PC** (after downloading `best.pt` from the notebook):

```bash
pip install -r requirements.txt
python smartpark_yolo.py --weights best.pt --source sample_inputs/lot_sample.mp4 --imgsz 1280
python smartpark_yolo.py --weights best.pt --source sample_inputs/lot_sample.mp4 --labels labels.json \
    --eval-frames 100 200 300 400 500 --baseline-ids 26 43 --imgsz 1280
```

Use the `--imgsz` value the notebook prints in section 5 (it matches our car size to the training car
size). On a laptop without a GPU, add `--detect-every 3` to keep the video smooth.

Frame 1 is left out of the evaluation on purpose: it is the frame the `--baseline-ids` come from, so the
midterm rule is right on those slots by construction there.

**Keyboard controls (smartpark_yolo.py, live view)**

| Key | Action |
|---|---|
| `SPACE` | pause / resume |
| `s` | save a screenshot to `outputs/` |
| `-` / `=` | make the display window smaller / larger |
| `q` / `ESC` | quit |

**Command-line options (smartpark_yolo.py)**

| Option | What it does |
|---|---|
| `--weights best.pt` | trained weights (required) |
| `--source` | video or image to test on (required) |
| `--spaces` | slot polygons, default `spaces.json` |
| `--imgsz 1280` | inference size; use the value the notebook prints in section 5 |
| `--conf 0.25` | minimum confidence for a detection to count |
| `--max-det 1000` | most boxes per frame (Ultralytics' default of 300 is too low for this lot) |
| `--all-classes` | count every class, not only `car` |
| `--detect-every 3` | run YOLO every 3rd frame only and reuse the boxes in between (faster on a CPU) |
| `--speed 2` | process every 2nd video frame |
| `--save out.mp4` | save the annotated video (`.mp4` / `.avi`) or image (`.jpg` / `.png`) |
| `--no-show` | don't open a window (Colab, or saving only) |
| `--show-conf` | print the confidence score on every box |
| `--scale 0.7` | display window size |
| `--no-stabilize` | turn off the drone drift correction |
| `--labels labels.json --eval-frames 100 200 ...` | score YOLO and the midterm detail rule on those frames; annotated frames and `wrong_slots.json` go to `--eval-dir` (default `eval_yolo/`) |
| `--detail 0.18` | midterm detail threshold used in the comparison |
| `--baseline-ids 26 43` | midterm baseline slots used in the comparison |

**Final results** *(fill in from the notebook run)*

| | Value |
|---|---|
| Dataset version | CARPK, Roboflow version [n], [train / valid / test] images |
| Model | YOLOv8s, [epochs run] of 30 epochs, imgsz 1024, best epoch [n] |
| Test split: precision / recall | [ ] / [ ] |
| Test split: mAP50 / mAP50-95 | [ ] / [ ] |
| Speed on a Colab T4 (pre + inference + post) | [ ] ms per image |
| Our footage, slot accuracy (frames 100–500) | YOLO [ ]% vs. midterm detail rule [ ]% |

## Setup

You need **Python 3.9 or newer**. No webcam needed, the program just reads image and video files.

```bash
# 1. clone the repo
git clone https://github.com/kaelaethr/SmartPark.git
cd SmartPark

# 2. (recommended) make a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. install the dependencies
pip install -r requirements.txt
```

## How to run

### Quick start (use the saved spaces)

`spaces.json` and `labels.json` in the repo were made for the drone footage, and `sample_inputs/lot_sample.mp4` is its first 20 seconds, so this works straight after cloning:

```bash
python smartpark.py --source sample_inputs/lot_sample.mp4 --detail 0.18 --baseline-ids 26 43
```

> Heads up: `spaces.json` is tied to the **first frame of one specific video** (and the frame width saved inside it). If you use a different video or a different camera position, you need to redo step 1 below.

### Full workflow with your own footage

**1. Define the parking spaces** (once per camera view)

```bash
python select_spaces.py --source path/to/your_video.mp4
```

- Left-click the 4 corners of a space. Click the **ground area between the painted lines**, not the car.
- Do this for **every** space, occupied or vacant.
- `u` = undo, `s` = save to `spaces.json`, `q` = quit.
- Space IDs are numbered in the order you click them.
- **Adding more spaces later:** if `spaces.json` already exists, the tool loads it and shows the old spaces in blue. Anything you click is added on top, in green, with the next free ID. Old spaces and their IDs never change, so your `labels.json` and `--baseline-ids` stay valid. Use `--fresh` if you really want to start over. A backup of the previous file is saved as `spaces.json.bak`.
- `u` only undoes spaces added in the current session, so you can't accidentally delete old ones.

**2. Run the monitor**

```bash
python smartpark.py --source path/to/your_video.mp4 --detail 0.18
```

0.18 is the threshold that fits our footage. For new footage, find your own with step 3 and `evaluate_frames.py --sweep`.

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
| `d` | show / hide the **Space Analysis** window (shows `d` = detail score, the one that decides, plus `e` = edge ratio and `f` = foreign ratio from the old rule). Scroll it with the slider at the bottom or the mouse wheel |
| `-` / `=` | make the display window smaller / larger |
| `s` | save a screenshot to `outputs/` |
| `e` | evaluate the current frame (needs `--labels`) |
| `l` | save `labels_draft.json` from the current result, so you only have to fix the wrong ones (check **every** space yourself) |
| `q` / `ESC` | quit |

### Command-line options (smartpark.py)

| Option | What it does |
|---|---|
| `--source` | image or video path (required) |
| `--spaces` | spaces file, default `spaces.json` |
| `--labels` | manual labels file for evaluation |
| `--rule detail` / `--rule classic` | how occupied is decided. `detail` (default) uses a texture score, `classic` uses the older edge and color rule |
| `--detail 0.18` | cutoff for the detail score. Our footage uses **0.18**, found with `evaluate_frames.py --sweep`. The built-in default (0.15) is a placeholder, so always pass this |
| `--threshold` | edge-ratio cutoff, classic rule only (default 0.12) |
| `--foreign` | foreign-color-ratio cutoff, classic rule only (default 0.40) |
| `--delta` | how different a pixel's color must be from the asphalt to count, classic rule only (default 14) |
| `--vacant-ids 21 22 23` | spaces you're sure are empty, used to estimate the asphalt color |
| `--baseline-ids 26 43` | spaces that are empty in the first frame but have a marking, stain or shadow, so they don't get flagged as occupied |
| `--speed 2` | play the video faster by processing every 2nd frame (can look choppy on slow machines) |
| `--analyze-every 3` | run the heavy space analysis every 3rd frame only (default 3). Video stays smooth and the red/green overlay updates a bit less often. Use `1` to analyze every frame |
| `--scale 0.7` | size of the display window. Default is automatic, so it fits your screen. Screenshots and processing stay full size |
| `--global-ref` | use one asphalt color for the whole lot instead of a local one per space |
| `--no-stabilize` | turn off the drone drift correction |

## Fixing wrong detections (false positives and false negatives)

Our `labels.json` was made on frame 532 of the full drone video (`DJI_0012.mp4`, not in the repo because of its size), so these commands use it.

On our drone footage, wet dark patches on the asphalt look a lot like dark cars when you only look at brightness. Raising `--foreign` removes the empty-but-red spaces but also turns dark cars green, so one global threshold can't fix both. To see which features actually separate the two cases:

```bash
python analyze_features.py --source DJI_0012.mp4 --labels labels.json --frame 532
```

**What we found:** on our labeled spaces the **detail score** (normalized gradient energy: windows, roof edges and body lines give a car lots of local detail, while even dark wet asphalt stays smooth) separated occupied from vacant perfectly (AUC 1.000), and it beat the edge and color features. It is now the default rule (`--rule detail`). The old rule is still available as `--rule classic`.

`labels.json` doesn't need all the spaces. About 60 to 100 spaces is enough, as long as it includes bright cars, dark cars, clean empty spaces, and empty spaces on wet asphalt. The script prints how well each feature separates occupied from vacant (AUC: 0.5 = useless, 1.0 = perfect), lists the current false positives and false negatives, and saves `features.csv`.

**Testing on many frames.** Parked cars don't move for a while, so the labels from one frame stay valid on nearby frames. `evaluate_frames.py` checks them on many frames in one go (the drone drifts and the noise changes between frames):

```bash
python evaluate_frames.py --source DJI_0012.mp4 --labels labels.json --detail 0.18 --baseline-ids 26 43
```

It prints accuracy, false positives and false negatives per frame, and flags spaces that are wrong again and again. Add `--sweep` to compare many detail thresholds across all tested frames and get the best one, and `--save-images` to save each tested frame to `eval_frames/` with the wrong spaces outlined in magenta (FP = vacant but red, FN = car but green). If a car arrived or left between frames, the affected spaces will be wrong, so check those IDs in the video.

## If the video is choppy

The `FPS` counter under the dashboard shows what you're getting. To speed things up:

1. **Press `d` to hide the Space Analysis window.** This is the biggest win: the edge, color and asphalt-reference work only exists to draw those tiles, so with the window closed the program computes the detail score and nothing else — about 4 to 5 times less work per analyzed frame. The occupied/vacant results are identical either way.
2. Raise `--analyze-every` (for example 4). The overlay still follows the drone every frame, only the occupied/vacant decision refreshes less often.
3. Don't use `--speed` unless you need it. Skipping frames makes motion look jumpy.
4. Convert the raw 4K video to 1080p. Decoding 4K is slow, and this also makes the file small enough to commit:
   ```bash
   ffmpeg -i DJI_0012.MOV -vf scale=1920:-2 -c:v libx264 -crf 20 sample_inputs/lot_1080.mp4
   ```
   The saved spaces still line up because every frame is resized to the same width anyway.

## Tuning tips

**Fastest way:** make a `labels.json` for one frame, then let the sweep pick the threshold:

```bash
python evaluate_frames.py --source path/to/your_video.mp4 --labels labels.json --sweep
```

It tries detail thresholds across several frames, scores each against your labels, and recommends the middle of the best range (safer than the edge). Press `l` in `smartpark.py` to get a draft `labels.json` to correct instead of typing every space by hand, and check every space yourself. Then label a **second, different frame** and evaluate on that one, so the final numbers aren't tuned on their own answers.

`tune.py` does the same search on a single frame and also covers the old classic rule (`--delta`, `--foreign`, `--threshold`).

Manual tuning:

1. Press `d` and look at the `d` numbers. Empty spaces should be close to 0, cars clearly higher.
2. Dark cars still showing as vacant? Lower `--detail` a little.
3. Empty spaces showing as occupied because of painted markings? Use `--baseline-ids` for those spaces, or raise `--detail` a little.
4. Spaces look too small or blurry? Raise `FRAME_WIDTH` at the top of `smartpark.py` and redo `select_spaces.py`.
5. Don't evaluate on the same frame you used for `--baseline-ids`. Those spaces are correct by construction there. Label a later frame instead.

## About `make_demo.py`

It draws a fake parking lot and writes `sample_inputs/lot_demo.jpg`, `spaces.json` and `labels.json`. Good for a quick test, but it **overwrites your `spaces.json` and `labels.json`**, so it asks before touching existing files. Answer `N` unless you really want the fake data.

## Results

Evaluated against 286 parking spaces labeled by hand on one frame of the drone footage.

**Feature selection** (`analyze_features.py`, 286 labeled spaces, 167 occupied / 119 vacant):

| Feature | AUC | Best single-threshold accuracy |
|---|---|---|
| **detail** (Sobel gradient / brightness) | **1.000** | **100.0%** |
| edge ratio | 0.993 | 96.5% |
| dL (brightness difference) | 0.878 | 82.9% |
| chroma | 0.869 | 80.1% |
| foreign-color ratio | 0.820 | 85.7% |

Texture was the only feature that separated occupied from vacant without a single error.
Color and brightness, which our first approach relied on, topped out around 85%.

**Multi-frame stability** (`evaluate_frames.py`, same labels applied to 12 frames across the video):

| Metric | Value |
|---|---|
| Average accuracy | 98.5% |
| Range | 96.5% - 99.3% |
| Stabilizer | locked on all 12 frames |

Note: the multi-frame test reuses one label set, so it measures stability over time rather
than generalization to a different set of vehicles.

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