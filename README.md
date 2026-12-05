# BdSL video dataset manager

## Motion reconstruction v2

The current experimental video-to-motion pipeline is documented in [docs/landmark_reconstruction_v2.md](docs/landmark_reconstruction_v2.md). Its avatar-independent output is under `data/processed/canonical_motion_v2/`; the VRM hand preview correction with local finger-shape fallback is under `data/processed/hand_retarget_v3_localshape/`. The latest quality summary is under `data/quality_reports/motion_v3_cross_gloss/`. The main frontend can compare source video with candidate arm and hand motion as described in [frontend/README.md](frontend/README.md). These outputs are for review; they have not been validated as linguistically accurate training data.

This repository contains the first dataset management component for OnuRonon. It registers original BdSL sign videos and their annotations. The starter vocabulary has provisional labels for `APNI` (আপনি), `CHA` (চা), and `KHAWA` (খাওয়া). A BdSL fluent reviewer should verify the labels and each recording. No example videos are included.

## Windows setup

From the repository directory in PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run dataset_tools/app.py
```

If PowerShell blocks activation, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m streamlit run dataset_tools/app.py` directly. Use a current Python version supported by the pinned dependency ranges (Python 3.11–3.13 recommended).

## Record a sign

Use a front facing camera. Keep both hands, upper body, and face visible. Use consistent lighting; prefer 1080p at 30 FPS. Record a neutral pose before and after the sign. Obtain the signer's consent and a BdSL expert's validation before marking a recording verified.

## Upload and annotate

1. Open **Upload**, choose an MP4, MOV, or AVI, a gloss, variant, signer ID, and dominant hand. Preview the video and select **Register recording**. Registration checks that OpenCV can decode the file and rejects duplicate content. The original bytes are saved without recompression.
2. Open **Recordings & annotations**, select the recording, preview it, and enter start and end times in seconds. Both boundaries may be blank until annotation is ready. Save edits there later. Select `verified` only after linguistic review and enter a reviewer ID.
3. Open **Validation & export** to see technical and annotation warnings and download the CSV, vocabulary JSON, manifest JSON, or validation report JSON. The dashboard summarizes recording and warning counts even when the dataset is empty.

To add a gloss or variant, edit `config/gloss_vocabulary.json`: add a unique `gloss_id`, a Bangla `label_bn`, a `variants` array, and a `linguistic_status`. Restart or rerun the app. The app reads these choices from the file rather than hardcoding them.

## Validate and test

The Validation & export page runs the checks on demand. It reports missing or unreadable videos, bad FPS/frame counts/dimensions, inconsistent video metadata, duplicate SHA-256 content, unknown gloss IDs, missing signer IDs, and invalid or missing sign boundaries. A technical pass does not mean a sign is linguistically correct.

```powershell
python -m pytest tests/test_dataset_tools.py -q
```

## Data contract (schema 1.0)

`data/metadata/recordings.csv` is UTF-8 with one row per video. Its columns, in order, are:

| Column | Meaning |
| --- | --- |
| `recording_id` | Stable generated `rec_` UUID. |
| `gloss_id`, `variant_id`, `signer_id` | Vocabulary key, selected variant, and signer pseudonym. |
| `video_path` | Relative path from repository root to untouched source file. |
| `fps`, `frame_count`, `width`, `height`, `duration_seconds` | OpenCV properties at registration; duration is frame count / FPS. |
| `sign_start_seconds`, `sign_end_seconds` | Decimal seconds in the source video; both blank until annotated. Must satisfy 0 ≤ start < end ≤ duration. |
| `dominant_hand` | `unknown`, `left`, `right`, or `both`. |
| `review_status` | `unreviewed`, `needs_revision`, or `verified`; technical validation never sets this field. |
| `reviewer_id`, `notes` | Reviewer pseudonym and free text. `verified` requires a reviewer ID. |
| `created_at` | UTC ISO 8601 registration timestamp, unchanged on edits. |

`config/gloss_vocabulary.json` has `schema_version: "1.0"` and a `glosses` array. Each entry has `gloss_id`, `label_bn`, `variants`, and `linguistic_status`. `dataset_manifest.json` combines the vocabulary and recording rows under `schema_version: "1.0"`; `read_manifest` can parse this export for downstream tools. `validation_report.json` contains `schema_version`, `recording_count`, and `issues` (`recording_id`, `category`, `code`, `message`). Exported files contain metadata only. Keep the referenced source videos alongside them for the next processing stage.

The CSV is written atomically, but the prototype assumes one person edits it at a time. Video preview depends on browser codec support. MOV and AVI can pass OpenCV validation while some browsers cannot preview them.

## Video to landmark extraction

The `src` package processes isolated sign videos from the dataset manager or from a folder such as `data/raw/SCHOOL/school_001.mp4`. It saves original observations, validity masks, frame indices, and timestamps for later reconstruction. It does **not** produce canonical 3D motion, an avatar animation, or model training data ready for direct use.

### Install and models on Windows

Run all commands from the repository root. PowerShell activation is optional and may be blocked by execution policy:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.download_models
```

The tested environment is Python 3.13 with MediaPipe Tasks 1.2.3. The downloader retrieves official Google Pose Full and Hand Full model bundles, checks their SHA-256 hashes, and stores them under ignored `models/`. Face processing requires one extra model:

```powershell
.\.venv\Scripts\python.exe -m scripts.download_models --face
```

The code uses the **MediaPipe Tasks Vision `PoseLandmarker`, `HandLandmarker`, and optional `FaceLandmarker` in VIDEO mode**. This version of MediaPipe has no `mp.solutions` interface. The three separate Tasks permit turning detailed face processing off. Pose Full, Hand Full, and Face model version 1 are used; the SHA-256 values live in `scripts/download_models.py` and each output JSON. See the official [Pose](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker), [Hand](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker), and [Face](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) documentation.

### Process videos

One video with its label inferred from the parent directory:

```powershell
.\.venv\Scripts\python.exe -m src.main --input data/raw/SCHOOL/school_001.mp4 --output data/processed
```

A whole directory (recursive, sequential processing):

```powershell
.\.venv\Scripts\python.exe -m src.main --input data/raw --output data/processed
```

Explicit CSV manifest with `video_path,gloss_id,signer_id,sample_id`:

```powershell
.\.venv\Scripts\python.exe -m src.main --input data/raw --manifest data/manifests/samples.csv --manifest-root . --output data/processed
```

The existing dataset manager's `data/metadata/recordings.csv` also works: its `recording_id` becomes `sample_id`. Its relative `video_path` values are rooted at the repository, so pass `--manifest-root .`:

```powershell
.\.venv\Scripts\python.exe -m src.main --input data/raw_videos --manifest data/metadata/recordings.csv --manifest-root . --output data/processed
```

Without a manifest, `gloss_id` is inferred from the immediate parent folder, `signer_id` is `unknown`, and JSON records `label_source: directory_inferred`. No filename is interpreted as a gloss. Duplicate sample stems in different folders require an explicit manifest with unique IDs. Outputs are never silently overwritten; use a new output directory for a new run.

Face landmarks, expression blendshapes, constant-FPS visualizations, and subsampling:

```powershell
.\.venv\Scripts\python.exe -m src.main --input data/raw/SCHOOL/school_001.mp4 --output data/processed --face --blendshapes --visualize --target-fps 15
```

`--visualize` writes an overlay MP4, a landmark-only MP4, and a wrist trajectory PNG. Individual flags are `--overlay`, `--landmarks-video`, and `--wrist-plot`. The landmark-only video can fill short visual gaps with `--interpolate-short-gaps 2`; the NPZ observations and masks remain unchanged. Colors distinguish body, left hand, and right hand. The diagnostic uses fixed image coordinates and plays frame by frame. MP4 uses a **constant playback FPS**, so variable source timing cannot be represented exactly there; exact timestamps remain in NPZ.

For clips with variable frame rate, install the optional PyAV dependency and use source presentation timestamps:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-pyav.txt
.\.venv\Scripts\python.exe -m src.main --input data/raw --output data/processed --decoder pyav
```

OpenCV mode uses `CAP_PROP_POS_MSEC` when monotonic and falls back to frame index / source FPS with a warning when it is unusable. PyAV mode rejects missing or non-monotonic presentation timestamps. `--target-fps` selects frames according to their source timestamps; it does not rewrite those timestamps. `source_fps` and the median interval based `processed_fps` are stored separately.

### Inspect output and quality

```powershell
.\.venv\Scripts\python.exe -m scripts.inspect_sample data/processed/school_001.npz
.\.venv\Scripts\python.exe -m pytest -q
```

Each successful sample has `<sample_id>.npz` and `<sample_id>.json`; each batch has `quality_summary.csv` and `processing.log`. Failed videos have an error row in the CSV and a traceback in the log, while other videos continue. Source videos are never modified. Large jobs are processed sequentially and frames are decoded one at a time, though landmark arrays accumulate in memory before NPZ compression.

The **landmark schema version is 1.0**. NPZ arrays have first axis `T`, one row per selected frame:

| Arrays | Shape and meaning |
| --- | --- |
| `timestamps`, `source_frame_indices` | `[T]` source presentation seconds and original decoded indices. |
| `pose_image_xyz`, `pose_world_xyz` | `[T,33,3]` normalized image coordinates and separate pose world estimate. |
| `left_hand_image_xyz`, `right_hand_image_xyz` | `[T,21,3]` image coordinates, assigned from model handedness. |
| `left_hand_world_xyz`, `right_hand_world_xyz` | `[T,21,3]` hand centered world estimates. |
| `pose_valid`, `left_hand_valid`, `right_hand_valid` | Boolean `[T,N]` masks. Missing numeric positions are `NaN`. |
| `pose_visibility`, `pose_presence` | `[T,33]` model scores where available; unavailable scores are `NaN`. |
| `left_hand_handedness_score`, `right_hand_handedness_score` | `[T]` model assignment confidence or `NaN`. |
| `pose_detected`, `left_hand_detected`, `right_hand_detected` | Boolean `[T]` detection flags. |
| `missing_landmark_count`, `large_motion_jump`, `hand_assignment_ambiguous` | `[T]` technical diagnostics. Jumps are image-coordinate threshold flags, not physical velocity. |
| `face_image_xyz`, `face_valid`, `face_detected` | Optional `[T,478,3]`, `[T,478]`, `[T]`. |
| `face_transform_matrix` | Optional `[T,4,4]` model facial transform; absent detections are `NaN`. |
| `face_blendshape_names`, `face_blendshape_scores` | Optional `[B]` and `[T,B]`, present when face mode is enabled; scores are `NaN` when absent. |

JSON records gloss/signer/sample IDs, label provenance, source/processed FPS, dimensions, timestamp source, coordinate descriptions, model files and hashes, and quality percentages. World coordinates for body and hands have **different origins** and cannot be concatenated as one 3D skeleton. Normalized image `z` is model relative depth; world output is a monocular estimate, not measured 3D ground truth. MediaPipe handedness can be affected by mirrored camera footage; uncertain or duplicate assignments are flagged, and the pipeline does not swap hands based on pose. Detection confidence does not establish BdSL correctness.

The next stage must resolve missed landmarks and handedness, infer a consistent canonical 3D skeleton, fit it to an avatar rig, and validate the resulting signs with BdSL experts before any generative training.
