# BdSL Gloss-to-Animation — Phase 1 Documentation

**Project:** OnuRonon — Bangla Sign Language (BdSL) Gloss-to-Animation  
**Phase:** Phase 1 — Video-to-Landmark Data Pipeline and Motion-Segment Metadata  
**Repository:** `E:\SPL-02\bdsl-g2motion`  
**Platform:** Windows PowerShell  
**Python environment:** `.venv`  
**Verified Python version:** Python 3.13.15  
**Purpose:** Project defense, implementation record, reproducibility, and future development reference.

---

## 1. Phase 1 Objective

The goal of Phase 1 is **not yet to train the generative motion model**. The first requirement is to build a reliable data pipeline that converts recorded Bangla Sign Language videos into structured numerical motion data.

```text
BdSL video
    ↓
Pose and hand landmark extraction
    ↓
Frame-by-frame landmark sequence
    ↓
Visual overlay for manual verification
    ↓
Landmark quality inspection
    ↓
Phase / sign-boundary annotation
    ↓
Validated motion data for later 3D reconstruction
```

The final output of this phase is machine-readable motion data that can later be converted into a unified 3D skeleton and used for avatar animation and generative-model training.

---

## 2. Why This Phase Comes Before the Generative Model

A diffusion model, Transformer, LSTM, or any other motion-generation model cannot learn a sign from a gloss label alone. For example, the model cannot learn:

```text
LOVE → correct body + hand movement
```

unless the project contains examples associating the gloss `LOVE` with actual motion. Therefore, the first requirement is:

```text
Gloss label + motion sequence
```

The long-term system is:

```text
Gloss
  ↓
Generative motion model
  ↓
Numerical skeletal motion
  ↓
3D retargeting
  ↓
Avatar animation
```

The generative model will ultimately generate **numerical skeletal motion**, not a Blender file or Three.js animation directly.

---

## 3. Dataset Available at the Start of Phase 1

The collected dataset contains about **50 word-level BdSL glosses**, with multiple recordings per gloss. The raw dataset is stored under:

```text
dataset/raw/<GLOSS>/
```

The current gloss folders include:

```text
ABSEBT, APPLICATION, BE_STRAIGHT, BREAK, BRING, CHEAT, COME,
COMPLAIN, COOK, DECORATE, DISHONEST, DISLOCATE, DREAM, ESCAPE,
EXPERIENCE, FORGET, GOSSIP, GUM, HALF, HEAR, HIDE, INSULT,
INVISIBLE, KEEP, LAUGH, LIE, LOVE, MEET, MIX, OFFICIAL, OR,
PARDON, PASS_044, PASS_050, PERMISSION, POLISH, PREVENT,
PUT_OFF_THE_LIGHT, REPORT, SAPARATE, SAVE, SLOW, START, STRIKE,
TALKING, TORTURE, TOUCH, TO_REJECT, TRAVEL, UNDERSTAND, WALK
```

`LOVE` was chosen as the first test gloss. Its directory is:

```text
dataset/raw/LOVE/
```

and it contains:

```text
video01.mp4
video02.mp4
...
video20.mp4
```

So `LOVE` has **20 separate recordings**.

---

## 4. Repository Structure Used in Phase 1

Relevant project structure:

```text
bdsl-g2motion/
│
├── assets/
│   └── avatar/
├── backend/
├── config/
├── configs/
├── data/
│   ├── cleaned_motion/
│   ├── landmarks/
│   ├── metadata/
│   ├── processed/
│   │   └── overlays/
│   └── reports/
├── dataset/
│   └── raw/
│       └── <GLOSS>/
│           └── videoXX.mp4
├── dataset_tools/
├── data_registry/
├── docs/
├── experiments/
├── frontend/
├── models/
│   ├── face_landmarker.task
│   ├── hand_landmarker.task
│   └── pose_landmarker_full.task
├── scripts/
│   ├── extract_landmarks.py
│   ├── trim_landmarks.py
│   ├── check_landmark_quality.py
│   ├── process_gloss.py
│   ├── create_phase_annotations.py
│   └── validate_phase_annotations.py
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── kinematics/
│   └── models/
└── tests/
```

### Raw-video storage decision

Although `data/raw_videos/` exists, the project uses:

```text
dataset/raw/
```

as the **single source of truth for original videos**. This avoids duplicated source files and confusion about which copy is authoritative.

---

## 5. MediaPipe Models

Available model files:

```text
models/face_landmarker.task        3,758,596 bytes
models/hand_landmarker.task        7,819,105 bytes
models/pose_landmarker_full.task   9,398,198 bytes
```

### Why separate Pose and Hand landmarkers were used

The first draft expected:

```text
models/holistic_landmarker.task
```

but that file was not present. The implementation was therefore changed to use:

- `PoseLandmarker`
- `HandLandmarker`

separately.

This also makes it easier to inspect body and hand tracking independently. `face_landmarker.task` is available but **facial/non-manual signals are not yet part of the current extraction pipeline**.

---

## 6. Main Implemented Script — `scripts/extract_landmarks.py`

### Purpose

This is the core Phase 1 extraction script. It converts one BdSL video into:

1. a numerical `.npz` landmark file;
2. an annotated overlay video for visual verification.

Example:

```text
dataset/raw/LOVE/video01.mp4
            ↓
scripts/extract_landmarks.py
            ↓
data/landmarks/LOVE/video01_landmarks.npz

data/processed/overlays/LOVE/video01_overlay.mp4
```

### Extracted information

MediaPipe Pose provides **33 pose landmarks**. The implementation stores:

```text
pose_normalized
pose_world
```

Each hand provides **21 landmarks**. The implementation stores:

```text
left_hand_normalized
left_hand_world
right_hand_normalized
right_hand_world
```

### Landmark array format

The arrays have the form:

```text
(number of frames, number of landmarks, 5)
```

Pose:

```text
(T, 33, 5)
```

Hand:

```text
(T, 21, 5)
```

The five stored values are conceptually:

```text
[x, y, z, visibility, presence]
```

Not every MediaPipe landmark type provides every field. When a value is unavailable, it is stored as `NaN`.

---

## 7. Why `NaN` Is Used for Missing Landmarks

A missing hand must not be represented as:

```text
0, 0, 0
```

because those values could be interpreted as a genuine coordinate. Missing observations are stored as:

```text
NaN
```

This explicitly means that no valid observation exists for that frame. It makes later QC, interpolation, filtering, and reconstruction safer.

---

## 8. Detection Validity Masks

The extractor also stores:

```text
pose_valid
left_hand_valid
right_hand_valid
```

For example:

```python
left_hand_valid[50] == True
```

means the left hand was detected at frame 50. `False` means the corresponding complete-hand detection was unavailable for that frame.

---

## 9. Pose and Hand Overlay

Upper-body pose connections include shoulders, elbows, wrists, and torso links. The hand overlay draws the 21-point hand skeleton.

The overlay is important because numerical output alone does not prove that tracking is semantically correct. A detector may produce coordinates while:

- tracking the wrong finger;
- swapping hands;
- jumping to the wrong body part;
- failing during overlap;
- losing a wrist or hand.

The overlay supports human verification of shoulder, elbow, wrist, palm, and fingertip tracking.

---

## 10. Handedness

MediaPipe returns handedness information. The code reads:

```python
hand_result.handedness[i][0].category_name
```

and separates the detections into `Left` and `Right` streams.

### Limitation

The current handedness assignment is frame-by-frame. During fast motion, occlusion, crossing hands, or hand overlap, the detector can temporarily swap identity. Later QC should detect this using temporal continuity and proximity to body wrist landmarks.

---

## 11. Video Processing and Timestamp Handling

OpenCV is used to read:

- FPS;
- width;
- height;
- frame count.

Frames are converted from BGR to RGB before MediaPipe inference.

The landmarker is used in `VIDEO` mode. Initial thresholds are:

```text
minimum detection confidence = 0.5
minimum presence confidence  = 0.5
minimum tracking confidence  = 0.5
```

Pose:

```text
num_poses = 1
```

Hands:

```text
num_hands = 2
```

For every frame, a timestamp is obtained from `CAP_PROP_POS_MSEC`. If timestamps are not increasing correctly, the implementation falls back to:

```text
frame_index × 1000 / FPS
```

and ensures that MediaPipe receives monotonically increasing integer timestamps.

---

## 12. First Landmark Extraction Command

From the project root:

```powershell
python scripts\extract_landmarks.py `
    --video "dataset\raw\LOVE\video01.mp4"
```

### Why it was used

This tested the complete pipeline on one known sample before scaling to the whole dataset. Starting with one sample reduces debugging complexity and makes it easy to inspect one input, one numerical output, and one overlay.

### Filename correction

An earlier attempt used:

```text
video_01.mp4
```

but the actual filename was:

```text
video01.mp4
```

The correct source path is:

```text
dataset\raw\LOVE\video01.mp4
```

---

## 13. First Successful Extraction Result

Verified input:

```text
Gloss: LOVE
File: dataset\raw\LOVE\video01.mp4
```

Video properties:

```text
FPS:        30.03003003003003
Frames:     118
Resolution: 720 × 1280
```

Detection results:

```text
Pose detection:       100.0%
Left hand detection:   98.3%
Right hand detection:  99.2%
```

Generated outputs:

```text
data\landmarks\LOVE\video01_landmarks.npz
```

and:

```text
data\processed\overlays\LOVE\video01_overlay.mp4
```

This was the first verified end-to-end success of Phase 1.

---

## 14. MediaPipe / LiteRT Console Messages

During successful processing, informational/warning messages appeared related to:

```text
LiteRT environment
CPU XNNPACK
sparsity tensors
input tensor memory alignment
NORM_RECT / IMAGE_DIMENSIONS
```

They were treated as non-fatal because all 118 frames were processed and both required outputs were successfully generated.

---

## 15. Inspecting the `.npz` Output

The following command started the Python REPL:

```powershell
python
```

Then NumPy was imported and the landmark file loaded:

```python
import numpy as np

data = np.load(
    "data/landmarks/LOVE/video01_landmarks.npz"
)
```

### Why

`numpy.load()` opens the compressed numerical output and allows direct inspection of arrays, shapes, data types, masks, and metadata.

The stored keys were checked with:

```python
print(data.files)
```

Verified output:

```text
[
 'gloss',
 'source_video',
 'timestamps_ms',
 'pose_normalized',
 'pose_world',
 'left_hand_normalized',
 'left_hand_world',
 'right_hand_normalized',
 'right_hand_world',
 'pose_valid',
 'left_hand_valid',
 'right_hand_valid',
 'fps',
 'width',
 'height'
]
```

---

## 16. Inspecting Shapes and Data Types

Command:

```python
for name in data.files:
    print(name, data[name].shape, data[name].dtype)
```

Verified result:

```text
gloss () <U4
source_video () <U28
timestamps_ms (118,) int64
pose_normalized (118, 33, 5) float32
pose_world (118, 33, 5) float32
left_hand_normalized (118, 21, 5) float32
left_hand_world (118, 21, 5) float32
right_hand_normalized (118, 21, 5) float32
right_hand_world (118, 21, 5) float32
pose_valid (118,) bool
left_hand_valid (118,) bool
right_hand_valid (118,) bool
fps () float32
width () int32
height () int32
```

Interpretation:

```text
118 = number of frames
33  = pose landmarks
21  = hand landmarks
5   = stored coordinate/confidence values
```

---

## 17. Checking Missing Detections

Commands:

```python
print("Pose missing:",
      np.sum(~data["pose_valid"]))

print("Left hand missing:",
      np.sum(~data["left_hand_valid"]))

print("Right hand missing:",
      np.sum(~data["right_hand_valid"]))
```

Verified result:

```text
Pose missing: 0
Left hand missing: 2
Right hand missing: 1
```

Therefore:

```text
Pose:       118 / 118 detected
Left hand:  116 / 118 detected
Right hand: 117 / 118 detected
```

---

## 18. Finding Exact Missing Frames

Commands:

```python
print(
    "Left missing frames:",
    np.where(~data["left_hand_valid"])[0]
)

print(
    "Right missing frames:",
    np.where(~data["right_hand_valid"])[0]
)
```

Verified result:

```text
Left missing frames: [108 111]
Right missing frames: [111]
```

This allowed the failures to be matched to exact frames in the overlay.

---

## 19. Finding Exact Missing Timestamps

Commands:

```python
left_missing = np.where(
    ~data["left_hand_valid"]
)[0]

right_missing = np.where(
    ~data["right_hand_valid"]
)[0]
```

Then:

```python
print(
    "Left missing timestamps:",
    data["timestamps_ms"][left_missing]
)

print(
    "Right missing timestamps:",
    data["timestamps_ms"][right_missing]
)
```

Verified result:

```text
Left missing timestamps: [3596 3696]
Right missing timestamps: [3696]
```

The missing detections occurred at approximately 3.596 s and 3.696 s.

---

## 20. Inspecting Missing Landmark Arrays

Commands:

```python
print(data["left_hand_normalized"][108])
print(data["left_hand_normalized"][111])
print(data["right_hand_normalized"][111])
```

The missing hand arrays contained `NaN` for all 21 hand landmarks, confirming that missing observations were represented correctly rather than replaced by fake coordinates.

---

## 21. Interpretation of the Missing Frames

The relevant overlay region was visually checked. The observed situation was:

> The actual sign had already finished and the signer was lowering the hands / leaving the signing pose.

Therefore the missing detection was not during the semantically important main motion of the `LOVE` sign.

This demonstrates why a detection percentage must be interpreted together with visual context. A 98.3% left-hand detection rate does not mean 1.7% of the actual linguistic sign was necessarily lost.

---

## 22. Important Design Correction — Do Not Blindly Trim the Beginning and Ending

A temporary preprocessing idea was to cut the video to the visible central sign only. A helper script was designed:

```text
scripts/trim_landmarks.py
```

The idea was:

```text
full landmark sequence
      ↓
select start frame
      ↓
select end frame
      ↓
save shortened sequence
```

However, this was reconsidered because sign motion can include:

```text
rest
  ↓
preparation
  ↓
stroke
  ↓
hold
  ↓
release
  ↓
return / transition
```

Preparation and release are useful for natural animation. For future continuous signing, transitions are even more important.

The current decision is therefore:

> Preserve the complete landmark sequence and annotate meaningful temporal phases separately.

Raw landmark data remains unchanged.

---

## 23. `scripts/trim_landmarks.py`

### Purpose

Creates a shortened copy of a landmark sequence using explicit start/end frame indices.

Example:

```powershell
python scripts\trim_landmarks.py `
    --input "data\landmarks\LOVE\video01_landmarks.npz" `
    --start 8 `
    --end 100 `
    --output "data\processed\trimmed\LOVE\video01_trimmed.npz"
```

### Current status

This remains useful for experiments or controlled subsets, but it is **not the default preprocessing strategy** because it can remove useful preparation/release/transition motion.

---

## 24. PowerShell vs Python REPL Error Encountered

A PowerShell command was accidentally entered inside the Python REPL:

```text
>>> python scripts\trim_landmarks.py ...
```

This produced a Python `SyntaxError`.

Reason:

- `>>>` means Python is expecting Python code;
- `python scripts\...` is a PowerShell command.

To return to PowerShell:

```python
exit()
```

Then commands are run from:

```text
(.venv) PS E:\SPL-02\bdsl-g2motion>
```

---

## 25. Frame Index vs Timestamp Error Encountered

An example used:

```text
--end 4812
```

but `--end` expected a **frame index**. The video has only 118 frames, so valid frame indices are:

```text
0–117
```

At about 30 FPS, 118 frames are only about 3.9 seconds. This reinforced the distinction between:

```text
frame index
```

and:

```text
timestamp in milliseconds
```

---

## 26. `scripts/check_landmark_quality.py`

### Purpose

Designed as an automatic first-pass QC tool for `.npz` files.

Checks include:

- total frames;
- pose detection rate;
- left-hand detection rate;
- right-hand detection rate;
- number of missing frames;
- longest consecutive missing gap;
- sudden frame-to-frame motion jumps;
- PASS / REVIEW / FAIL status.

Example command:

```powershell
python scripts\check_landmark_quality.py `
    --input "data\processed\trimmed\LOVE\video01_trimmed.npz"
```

The same QC logic can also be adapted to full landmark sequences.

### Why QC is necessary

With roughly 50 glosses and multiple recordings per gloss, manually inspecting every numerical array is impractical. QC helps identify suspicious samples for targeted visual review.

### Motion-jump logic

A sudden large change between consecutive coordinates may indicate:

- tracking error;
- handedness swap;
- occlusion failure;
- or genuine fast motion.

Therefore jump detection should **flag for review**, not automatically declare the sample incorrect. Initial thresholds are diagnostic only and should later be calibrated from dataset statistics.

---

## 27. `scripts/process_gloss.py`

### Purpose

Designed to process all videos inside one gloss folder.

Example:

```powershell
python scripts\process_gloss.py --gloss LOVE
```

Intended outputs:

```text
data/landmarks/LOVE/
├── video01_landmarks.npz
├── video02_landmarks.npz
├── ...
└── video20_landmarks.npz
```

and:

```text
data/processed/overlays/LOVE/
├── video01_overlay.mp4
├── video02_overlay.mp4
├── ...
└── video20_overlay.mp4
```

The design includes:

- automatic video discovery;
- progress display;
- skipping existing outputs;
- exception handling;
- success/failure summary.

### Output-count verification commands

Landmarks:

```powershell
(Get-ChildItem ".\data\landmarks\LOVE\*.npz").Count
```

Expected after full LOVE processing:

```text
20
```

Overlays:

```powershell
(Get-ChildItem ".\data\processed\overlays\LOVE\*.mp4").Count
```

Expected:

```text
20
```

---

## 28. Phase Annotation Instead of Destructive Trimming

The preferred temporal representation is:

```text
PRE-REST
PREPARATION
STROKE
HOLD
RELEASE
POST-REST / TRANSITION
```

Not every sign is required to contain every phase. A visible hold may be absent.

This matters because isolated-sign playback should look like:

```text
neutral
   ↓
preparation
   ↓
main sign
   ↓
release
   ↓
neutral
```

and future continuous signing should support:

```text
SIGN A
   ↓
transition
   ↓
SIGN B
```

rather than forcing every sign to restart from an artificial neutral state.

---

## 29. `scripts/create_phase_annotations.py`

### Purpose

Creates a CSV template containing one row per video/landmark sample.

Command:

```powershell
python scripts\create_phase_annotations.py --gloss LOVE
```

Output:

```text
data\metadata\LOVE_phase_annotations.csv
```

Fields:

```text
gloss
video
total_frames
preparation_start
stroke_start
hold_start
hold_end
stroke_end
release_end
notes
```

Example template:

```csv
gloss,video,total_frames,preparation_start,stroke_start,hold_start,hold_end,stroke_end,release_end,notes
LOVE,video01.mp4,118,,,,,,,
LOVE,video02.mp4,121,,,,,,,
LOVE,video03.mp4,116,,,,,,,
```

### Meaning of fields

- `preparation_start`: first deliberate movement toward producing the sign;
- `stroke_start`: beginning of the primary linguistically meaningful movement;
- `stroke_end`: end of the primary movement;
- `hold_start`: optional beginning of a meaningful hold;
- `hold_end`: optional end of a meaningful hold;
- `release_end`: end of the sign's release/return movement;
- frames before `preparation_start`: pre-rest;
- frames after `release_end`: post-rest/post-sign behavior.

No raw frames are deleted.

---

## 30. `scripts/validate_phase_annotations.py`

### Purpose

Checks that manually entered phase annotations are internally valid.

Command:

```powershell
python scripts\validate_phase_annotations.py `
    --input "data\metadata\LOVE_phase_annotations.csv"
```

Validation includes:

- integer validity;
- frame-range validity;
- `preparation_start <= stroke_start`;
- `stroke_start <= stroke_end`;
- `stroke_end <= release_end`;
- hold start/end consistency;
- hold frame ordering.

A hold is optional. For example, this is valid:

```text
preparation_start = 8
stroke_start      = 20
hold_start        = blank
hold_end          = blank
stroke_end        = 75
release_end       = 101
```

---

## 31. Future Frame-Level Phase Labels

The boundary annotations can later be converted into a frame-by-frame label array:

```text
Frame 0   → PRE_REST
Frame 1   → PRE_REST
...
Frame 8   → PREPARATION
...
Frame 20  → STROKE
...
Frame 80  → HOLD
...
Frame 90  → RELEASE
...
Frame 105 → POST_REST
```

A sample can therefore eventually contain both:

```text
118 × skeletal landmark frames
```

and:

```text
118 × phase labels
```

This may later support duration modeling, transition modeling, motion analysis, conditioning, and evaluation.

---

## 32. Important Coordinate-System Warning

The current extractor stores:

```text
pose_world
hand_world
```

but these must **not be naively concatenated** into a single 3D skeleton.

The body and hand world-coordinate outputs can use different origins / coordinate frames. Therefore the next 3D stage must solve:

```text
body coordinate frame
        +
hand local coordinate frame
        ↓
unified body + hand skeleton
```

The normalized image-space coordinates are also useful because body and hand detections come from the same image and can support wrist matching and handedness-swap checks.

---

## 33. Current `.npz` Data Schema

The main landmark file contains:

```text
gloss
source_video
timestamps_ms
pose_normalized
pose_world
left_hand_normalized
left_hand_world
right_hand_normalized
right_hand_world
pose_valid
left_hand_valid
right_hand_valid
fps
width
height
```

Verified `LOVE/video01` shapes:

```text
timestamps_ms          (118,)
pose_normalized        (118, 33, 5)
pose_world             (118, 33, 5)
left_hand_normalized   (118, 21, 5)
left_hand_world        (118, 21, 5)
right_hand_normalized  (118, 21, 5)
right_hand_world       (118, 21, 5)
pose_valid             (118,)
left_hand_valid        (118,)
right_hand_valid       (118,)
```

---

## 34. Files Created / Designed in Phase 1

### `scripts/extract_landmarks.py`

**Status:** Implemented and successfully executed on `LOVE/video01.mp4`.

**Description:** Core video-to-landmark extractor. Runs pose and hand landmarkers, separates hands, stores landmarks, timestamps and masks, and creates an overlay video.

### `data/landmarks/LOVE/video01_landmarks.npz`

**Status:** Verified generated artifact.

**Description:** Numerical output for the first LOVE recording.

### `data/processed/overlays/LOVE/video01_overlay.mp4`

**Status:** Verified generated artifact.

**Description:** Visual tracking output used for manual QC.

### `scripts/trim_landmarks.py`

**Status:** Helper/experimental design; not the preferred default preprocessing method.

**Description:** Creates a shortened copy using explicit frame boundaries without altering raw landmarks.

### `scripts/check_landmark_quality.py`

**Status:** Designed for automatic QC.

**Description:** Calculates detection rates, missing gaps, motion jumps, and PASS/REVIEW/FAIL status.

### `scripts/process_gloss.py`

**Status:** Designed for batch extraction of one gloss.

**Description:** Processes every supported video in a gloss folder, skips existing outputs, and reports failures.

### `scripts/create_phase_annotations.py`

**Status:** Designed for temporal annotation metadata.

**Description:** Builds a CSV template from available landmark files.

### `scripts/validate_phase_annotations.py`

**Status:** Designed for metadata validation.

**Description:** Checks frame limits and temporal phase ordering.

### `data/metadata/LOVE_phase_annotations.csv`

**Status:** Intended output of the phase-template script.

**Description:** Stores per-video temporal boundaries while keeping full landmark sequences unchanged.

---

## 35. Command Reference and Why Each Command Was Used

### Run extraction

```powershell
python scripts\extract_landmarks.py `
    --video "dataset\raw\LOVE\video01.mp4"
```

**Use:** Converts one raw video into landmarks and an overlay.

### Enter Python REPL

```powershell
python
```

**Use:** Interactively inspect the generated numerical data.

### Import NumPy

```python
import numpy as np
```

**Use:** Required for loading and analyzing `.npz` files.

### Load data

```python
data = np.load(
    "data/landmarks/LOVE/video01_landmarks.npz"
)
```

**Use:** Opens the saved landmark output.

### List arrays

```python
print(data.files)
```

**Use:** Verifies the saved schema.

### Print shapes and types

```python
for name in data.files:
    print(name, data[name].shape, data[name].dtype)
```

**Use:** Confirms dimensional consistency and data types.

### Count missing detections

```python
print("Pose missing:", np.sum(~data["pose_valid"]))
print("Left hand missing:", np.sum(~data["left_hand_valid"]))
print("Right hand missing:", np.sum(~data["right_hand_valid"]))
```

**Use:** Measures detector coverage.

### Locate missing frames

```python
np.where(~data["left_hand_valid"])[0]
np.where(~data["right_hand_valid"])[0]
```

**Use:** Finds exact frame indices for visual review.

### Locate missing timestamps

```python
left_missing = np.where(~data["left_hand_valid"])[0]
right_missing = np.where(~data["right_hand_valid"])[0]

data["timestamps_ms"][left_missing]
data["timestamps_ms"][right_missing]
```

**Use:** Maps missing detections to actual video time.

### Inspect a frame's landmarks

```python
print(data["left_hand_normalized"][108])
```

**Use:** Confirms whether coordinates are valid or represented as `NaN`.

### Exit Python

```python
exit()
```

**Use:** Returns to PowerShell for running scripts.

### Batch process a gloss

```powershell
python scripts\process_gloss.py --gloss LOVE
```

**Use:** Avoids calling the extractor manually 20 times.

### Count batch landmark outputs

```powershell
(Get-ChildItem ".\data\landmarks\LOVE\*.npz").Count
```

**Use:** Confirms batch completeness.

### Count overlay outputs

```powershell
(Get-ChildItem ".\data\processed\overlays\LOVE\*.mp4").Count
```

**Use:** Confirms visual-QC output completeness.

### Create phase metadata

```powershell
python scripts\create_phase_annotations.py --gloss LOVE
```

**Use:** Produces one temporal-annotation row per sample.

### Validate phase metadata

```powershell
python scripts\validate_phase_annotations.py `
    --input "data\metadata\LOVE_phase_annotations.csv"
```

**Use:** Prevents invalid boundaries from entering later processing.

---

## 36. What Has Been Directly Verified So Far

The following was verified through actual execution and inspection:

- `.venv` is active;
- Python 3.13.15 is in use;
- raw LOVE videos are accessible;
- `video01.mp4` exists;
- MediaPipe pose model loads;
- MediaPipe hand model loads;
- OpenCV reads the video;
- 118 frames were processed;
- FPS ≈ 30.03;
- resolution is 720 × 1280;
- pose detection is 100%;
- left-hand detection is 98.3%;
- right-hand detection is 99.2%;
- `.npz` numerical output was generated;
- overlay video was generated;
- output dimensions are correct;
- validity masks work;
- missing observations are stored as `NaN`;
- exact missing frames and timestamps were found;
- missing frames occurred after the main sign while the signer was lowering hands;
- preserving the complete sequence is preferable to blindly trimming it.

---

## 37. Designed but Not Yet Fully Dataset-Validated

The following should **not** be claimed as fully validated across the dataset until executed successfully at scale:

- batch extraction of all 20 LOVE videos;
- batch extraction of all ~50 glosses;
- QC threshold calibration;
- phase annotation of all samples;
- full validation of all phase metadata;
- temporal left/right hand identity correction;
- missing-frame interpolation where appropriate;
- unified pose-hand 3D reconstruction;
- avatar retargeting;
- generative-model training.

This distinction is important for an accurate project defense.

---

## 38. Current Preferred Pipeline

```text
dataset/raw/<GLOSS>/videoXX.mp4
             ↓
     extract_landmarks.py
             ↓
data/landmarks/<GLOSS>/videoXX_landmarks.npz
             ↓
visual verification using overlay
             ↓
automatic/manual quality checking
             ↓
phase annotation metadata
             ↓
validated full motion sequence
             ↓
NEXT PHASE: unified 3D reconstruction
```

---

## 39. Why Full Motion Is Preserved

The project aims to generate motion rather than a single static hand configuration. The avatar eventually needs to know how to:

- move into a sign;
- perform it;
- hold if necessary;
- release it;
- transition to the next sign.

Therefore rest, preparation, release, and transitions can be useful and should not be destroyed prematurely.

---

## 40. Why Start with Isolated Signs

Sentence-level signing adds:

- timing variation;
- coarticulation;
- transition generation;
- duration modeling;
- carry-over of hand pose;
- sentence context;
- non-manual signals.

The isolated-sign stage provides a simpler environment for validating landmark extraction, reconstruction, retargeting, and generative motion before moving to continuous signing.

---

## 41. Defense Explanation — Why MediaPipe?

MediaPipe provides a practical way to extract body and hand motion from ordinary RGB videos without a professional optical motion-capture studio. It gives:

- body pose landmarks;
- 21-point hand landmarks;
- normalized coordinates;
- world-coordinate outputs;
- handedness;
- video-mode tracking.

However, MediaPipe output is treated as an **observation**, not automatically as the final animation skeleton. Additional coordinate alignment and reconstruction are still required.

---

## 42. Defense Explanation — Why Save Both Normalized and World Coordinates?

### Normalized coordinates are useful for

- overlay visualization;
- image-relative motion analysis;
- body-hand association;
- wrist matching;
- handedness-swap checks.

### World coordinates are useful for

- 3D geometry;
- body limb structure;
- reconstruction experiments;
- motion analysis.

Both are stored now so the original videos do not need to be reprocessed unnecessarily later.

---

## 43. Defense Explanation — Why Save the Overlay?

A successful inference call does not guarantee correct tracking. The overlay allows direct verification of whether landmarks correspond to the correct:

- hand;
- finger;
- wrist;
- arm;
- visible movement.

This is an essential quality-control stage before using the data for ML.

---

## 44. Defense Explanation — Why Multiple Recordings per Gloss?

A generative model should not memorize a single exact animation. Multiple recordings provide variation in:

- timing;
- hand trajectory;
- speed;
- small pose differences;
- natural execution variability.

For example, 20 `LOVE` recordings can represent a distribution of valid `LOVE` motions rather than one fixed animation.

---

## 45. Defense Explanation — Why Not Just Store One Animation per Gloss?

A lookup system could store:

```text
LOVE → one animation file
```

but this would not naturally model variation, timing, transitions, or coarticulation. The intended system is:

```text
gloss condition + learned motion distribution
                       ↓
                generated motion
```

Therefore the dataset and motion-learning pipeline are necessary.

---

## 46. Defense Explanation — Can a New Gloss Be Added Without Training?

Not automatically. A class-conditioned model does not understand a completely unseen gloss simply because the label is added to a vocabulary file. A new gloss normally requires motion examples and some form of retraining, fine-tuning, or a future compositional/generalized representation.

---

## 47. Current Limitations

1. RGB-video landmark tracking is not perfect.
2. Hands can disappear temporarily.
3. Handedness may switch in difficult frames.
4. Occlusion may create tracking errors.
5. Pose and hand 3D coordinate frames are not yet unified.
6. Face/non-manual motion is not yet integrated.
7. Phase annotation is currently manual/semi-manual.
8. QC thresholds are preliminary.
9. Only the first LOVE extraction has been deeply validated so far.

These limitations define the next engineering tasks rather than invalidating the current phase.

---

## 48. Immediate Next Steps

```text
1. Process several more videos
       ↓
2. Verify overlay consistency
       ↓
3. Run/improve QC
       ↓
4. Annotate sign phases
       ↓
5. Batch-process usable recordings
       ↓
6. Detect/correct left-right tracking swaps
       ↓
7. Handle short landmark gaps where appropriate
       ↓
8. Align pose and hand coordinate frames
       ↓
9. Construct unified 3D skeleton
       ↓
10. Replay motion on target avatar
       ↓
11. Validate signs visually / with BdSL reviewers
       ↓
12. Build ML-ready gloss-motion dataset
       ↓
13. Train a simple baseline
       ↓
14. Train conditional generative model
```

---

## 49. Phase 1 Achievement Summary

Phase 1 established the foundation of the gloss-to-animation system. The project can now take a real BdSL video such as:

```text
LOVE/video01.mp4
```

and convert it into:

```text
118 timestamped frames
+
33 body pose landmarks per frame
+
21 left-hand landmarks per frame
+
21 right-hand landmarks per frame
+
validity masks
+
video metadata
+
visual overlay
```

The first verified sample achieved:

```text
Pose:       100.0%
Left hand:   98.3%
Right hand:  99.2%
```

The few missing detections occurred near the end, after the meaningful sign motion, while the signer was lowering the hands.

The design was also improved by deciding to preserve the complete sequence and annotate sign phases rather than destructively cutting initial/final motion.

---

## 50. Short Defense Summary

> In Phase 1, we built the video-to-motion-data pipeline for the BdSL gloss-to-animation system. Raw word-level sign videos are processed using MediaPipe Pose and Hand Landmarker. For every frame, we store body and both-hand landmarks, timestamps, detection-validity masks, and video metadata in NumPy NPZ files. We also generate overlay videos to visually verify tracking quality. On the first LOVE sample, all 118 body-pose frames were detected, with only two missing left-hand frames and one missing right-hand frame; those misses occurred after the actual sign while the signer was lowering the hands. Missing observations are preserved as NaN rather than fake zero coordinates. We also decided not to blindly trim the beginning and ending of signs, because preparation, release, and transition motion are important. Instead, we designed a phase-annotation system for preparation, stroke, hold, release, and rest regions. The next major technical step is to validate this across the dataset and align body and hand coordinates into one unified 3D skeleton for avatar animation.

---

## 51. Key Files at the End of Current Work

```text
dataset/raw/LOVE/video01.mp4
    Original source video

models/pose_landmarker_full.task
    MediaPipe body pose model

models/hand_landmarker.task
    MediaPipe hand model

models/face_landmarker.task
    Face model available for later non-manual signals

scripts/extract_landmarks.py
    Core video-to-landmark extractor

data/landmarks/LOVE/video01_landmarks.npz
    Verified numerical output

data/processed/overlays/LOVE/video01_overlay.mp4
    Verified visual QC output

scripts/check_landmark_quality.py
    Automatic QC design

scripts/process_gloss.py
    Batch processor for one gloss

scripts/trim_landmarks.py
    Optional experimental subset helper; not default preprocessing

scripts/create_phase_annotations.py
    Creates sign-phase annotation CSV

scripts/validate_phase_annotations.py
    Validates phase annotation consistency

data/metadata/LOVE_phase_annotations.csv
    Intended phase metadata file
```

---

## 52. Final Phase 1 Design Principle

The central principle established in this phase is:

```text
DO NOT throw information away too early.
```

- raw videos remain unchanged;
- raw landmark extraction remains unchanged;
- missing observations remain explicit;
- temporal phases are stored as metadata;
- later stages can choose which frames are needed for a specific task.

This makes the pipeline reproducible, auditable, and suitable for later machine-learning and animation experiments.
