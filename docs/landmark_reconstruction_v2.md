# Landmark reconstruction v2: audit and wrist-preserving arm retargeting

## Scope and evidence

This audit inspected the repository as it exists on 29 November 2026. The working tree already contains extensive uncommitted work. The v2 implementation adds `configs/motion_v2.json`, `scripts/build_motion_v2.py`, `scripts/export_motion_v2_preview.py`, and `tests/test_motion_v2.py`; its results are under ignored, versioned `data/processed/motion_v2/` and `data/quality_reports/motion_v2/`. `tests/test_video_reader.py` now skips its optional PyAV test when PyAV raises `ImportError` because Windows Application Control blocks its DLL. The frontend viewer and its README now support a source-video comparison route for review. Raw videos, landmark NPZ files, cleaned motion, canonical motion, and the legacy frontend motion assets were not changed.

There are 1,020 MP4 files in `dataset/raw`, but only 22 legacy landmark NPZ files: 20 LOVE, one COME, one TOUCH. Only LOVE/video01 has a complete legacy canonical/IK chain. These 22 recordings are the available quantitative evaluation set; they do not establish accuracy across 50 glosses or different signers. Signer identities and recording orientation metadata are absent from the legacy NPZ schema.

## Current dependency graph

```text
dataset/raw/<GLOSS>/<VIDEO>.mp4
  ├─ scripts/extract_landmarks.py → data/landmarks/<GLOSS>/<VIDEO>_landmarks.npz
  │                                  data/processed/overlays/<GLOSS>/<VIDEO>_overlay.mp4
  └─ src/main.py + src/video_reader.py + src/landmark_extractor.py
       → independent schema-1.0 NPZ/JSON outputs selected by --output

data/landmarks/..._landmarks.npz
  → scripts/interpolate_short_gaps.py → data/cleaned_motion/..._cleaned.npz
       ├─ scripts/build_canonical_hands.py → data/processed/canonical_hands/...npz
       └─ scripts/build_canonical_motion.py + canonical_hands
            → data/processed/canonical_motion/...npz
                 → scripts/build_ik_targets.py → data/processed/ik_targets/...npz
                      → scripts/calibrate_ik_targets.py → data/processed/calibrated_ik/...npz
                           → scripts/build_vrm_arm_rotations.py → data/processed/vrm_rotations/...npz
                                → scripts/export_vrm_rotations.py → frontend/public/motion.json
                                     → frontend/src/App.tsx + frontend/public/avatar.vrm

data/landmarks/...npz → scripts/reconstruct_motion.py → data/reconstructed/...npz
                                               → data/quality_reports/reconstruction_v1/
data/landmarks/...npz → scripts/build_motion_v2.py → data/processed/motion_v2/...npz
                                               → data/quality_reports/motion_v2/
```

The `src/` extraction path has a different schema (`timestamps` in seconds and per-point validity). It is not interchangeable with the legacy `timestamps_ms`/frame-validity schema. The frontend defaults to the experimental four-arm-bone quaternion JSON from `frontend/public/motion.json`. The `?preview=GLOSS/video` route loads exported v2 arm motion and the source video for inspection; it does not change the default playback.

## Stage audit and prioritized diagnosis

1. **Retargeting, confirmed high severity.** `build_ik_targets.py` separately normalizes the shoulder-to-elbow and elbow-to-wrist vectors, then extends them to fixed avatar lengths (0.2404 m and 0.2642 m). This moves the wrist target. For the fully traced LOVE/video01, the median displacement from the signer wrist after scaling by avatar shoulder width is 13.5 cm left and 10.2 cm right. This is already a large error before quaternion generation or rendering. `calibrate_ik_targets.py` also hard-codes one avatar's shoulder positions and writes only LOVE/video01. These are baseline errors in target construction, not MediaPipe detection errors.
2. **Coordinate depth and hand placement, high uncertainty.** Pose-world landmarks are hip-centered body estimates. Hand-world landmarks are hand-centered estimates. The legacy canonical hand script correctly extracts local hand shape, but its `left_palm_rotation`/`right_palm_rotation` are in the hand model's world axes and cannot be applied as pose-world or VRM rotations without an explicit frame calibration. The pose wrist supplies global hand location in the current chain. Monocular depth remains uncertain, especially with hands near the face.
3. **Temporal and identity handling, medium severity.** Legacy extraction trusts MediaPipe's per-frame handedness label and overwrites repeated same-side detections; it does not use temporal continuity or pose wrist association. OpenCV presentation timestamps fall back to `frame_index/fps` and then force monotonically increasing integer milliseconds. The gap interpolator uses frame index, not elapsed time. The v1 reconstruction applies a local quadratic filter to each landmark independently, which can alter fast movements. The `stabilize_ik_motion.py` path also restores fixed lengths after smoothing and can move wrists again.
4. **Visual and dataset validation, high remaining risk.** The old `render_reconstruction_audit.py` projects pose-world coordinates into a separate diagnostic panel; it is not camera calibrated. The frontend has `inspectIKError` for target-to-rendered joint comparison, but this only checks whether rendering matches its own target. No independently annotated 2D or 3D ground truth was found. The 22 extracted recordings are heavily concentrated in LOVE.

Legacy pose and hand data for these 22 files have median normalized image-space pose-wrist to hand-wrist differences of 0.0098 (COME), 0.0129 (LOVE), and 0.0152 (TOUCH); 95th percentiles are 0.0540, 0.0272, and 0.0407. This suggests the first confirmed large mismatch in the traced sample occurs at IK target construction. It does not prove the pose-world wrist is accurate in depth. When both hands and both pose wrists are detected, no frame in these files had the swapped 2D assignment lower than the current assignment by at least 0.03 normalized image units; crossings and other glosses still need explicit evaluation.

## V2 method and conventions

`build_motion_v2.py` reads legacy landmark files without modifying them. It builds a torso basis from shoulder and hip landmarks in pose-world coordinates: X points from MediaPipe left shoulder to right shoulder, Y from hip center toward shoulder center, and Z is X cross Y. The origin is the shoulder center. One median shoulder width per recording normalizes body positions. Every frame is retained, including preparation and return-to-rest frames.

The avatar-independent `pose_body` and `left/right_wrist_body` are in shoulder-width units. The hand-world data are reduced to `left/right_hand_local` by subtracting the hand-world wrist within each frame. This is finger geometry in MediaPipe hand-world units, **not a globally registered hand trajectory**. `left/right_palm_orientation_uncalibrated` explicitly flags the missing rotation calibration. Source-to-avatar rotation is the prior candidate 180° Y rotation, recorded in the output; its visual correctness has not been established.

For each arm, the signer shoulder-to-wrist vector in torso space is scaled by the avatar's measured shoulder width from its VRM rest hierarchy. The resulting wrist target is placed at the avatar's measured shoulder location. The two-bone IK uses actual rest-pose upper-arm and forearm lengths. The observed elbow determines the bend plane, with the preceding pole used only when the measured pole degenerates. A target outside the reachable interval is clipped to the nearest reach and flagged by `*_avatar_unreachable`. A short, internally bracketed gap (default at most two frames) is linearly interpolated using actual `timestamps_ms` and flagged by `*_wrist_estimated`. Long gaps, endpoint gaps, and unobserved source data remain missing. There is no automatic smoothing in v2; this isolates the retargeting correction from temporal filtering.

`generate_arm_rotations` from the existing retargeting script computes raw local upper/lower arm quaternions using the VRM rest hierarchy, checks forward-kinematics position error, and enforces quaternion sign continuity. SciPy is currently importable in the project venv; a future NumPy-only quaternion implementation would remove that dependency. The output has arm rotations only. Wrist orientation, finger rotations, torso/head/face retargeting, and calibrated hand-world-to-pose-world orientation are still open work.

### Output schema

Each `data/processed/motion_v2/<GLOSS>/<VIDEO>_motion_v2.npz` has `timestamps_ms (T,)`, `timestamp_discontinuity (T,)`, `hand_identity_swap_warning (T,)`, `pose_body (T,33,3)`, `torso_basis_pose_world (T,3,3)`, `shoulder_center_pose_world (T,3)`, `body_scale_m`, source metadata, and mapping metadata. For each side it has `hand_local (T,21,3)`, `hand_observed (T,)`, `hand_wrist_image_xy (T,2)`, `pose_wrist_image_xy (T,2)`, `wrist_image_disagreement (T,)` in normalized image width/height units, `wrist_body (T,3)`, `wrist_observed/estimated/usable (T,)`, `avatar_wrist_target (T,3)`, `avatar_arm_targets (T,3,3)` in shoulder/elbow/wrist order, `avatar_unreachable (T,)`, and `upper_arm_local_quat/lower_arm_local_quat (T,4)` in XYZW order. Missing vectors and rotations are NaN; masks distinguish observation from estimation. The image-space identity warning flags frames where swapping both hands reduces total pose-wrist distance by more than 0.03 normalized units; it is a review indicator, not an automatic relabeling. A timestamp discontinuity is an interval greater than 1.5 times the recording's median interval. The report CSV/JSON records detection rates, 2D agreement, identity/timing warnings, baseline and v2 wrist displacement, reach flags, and FK errors per recording.

## Reproduce and evaluate

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_motion_v2.py -q
.\.venv\Scripts\python.exe scripts/build_motion_v2.py
```

The second command preserves existing v2 files. On a repeat run it recomputes and verifies every stored array, reports `EXISTING_VERIFIED`, and regenerates the metrics report. It rejects a mismatched output rather than overwriting it. `configs/motion_v2_rerun.json` is a ready-to-use copy with separate `motion_v2_rerun` output/report roots; run it with `--config configs/motion_v2_rerun.json`. The config reader accepts UTF-8 files with or without the BOM written by Windows PowerShell. Add `--gloss COME` to restrict processing. Set new output/report roots to create another distinct version.

The initial run processed all 22 available landmark recordings with no file errors. Median per-recording **legacy target-construction wrist error** was: COME 12.55/10.31 cm, LOVE 13.42/9.92 cm, TOUCH 11.75/12.60 cm (left/right). Across the evaluated frames, v2's maximum target displacement was below 0.00001 cm and FK wrist error below 0.00002 cm. No wrist target was outside avatar reach. These figures measure agreement with the pose-world wrist target after body-to-avatar scaling; they do **not** measure agreement with an independently verified source-video wrist or prove the animation looks correct. The five synthetic tests cover torso coordinates, time-aware missing-frame interpolation, two-bone lengths, unreachable target flags, and hand-local coordinates. The full suite finished with 20 passed and one optional PyAV test skipped because its DLL is blocked in this Windows environment.

## Next validation gates

1. Inspect source video, 2D overlays, pose-world and v2 wrist trajectories on a stratified set across many glosses, crossings, face-level signs, subtle motion, and different signers. Extract more glosses into versioned paths first; the current 22 files are insufficient for dataset-wide conclusions.
2. Annotate a small held-out set of 2D wrist, elbow, and fingertip locations to measure reprojection and identity independently of MediaPipe. Use camera information if available; otherwise report depth uncertainty explicitly.
3. Calibrate image/pose/hand orientation and source-to-avatar mapping. Add wrist and finger rotation retargeting with angular continuity and visual comparison before switching the frontend to v2.
4. Only then compare temporal reconstruction methods using stroke amplitude, timing, direction changes, hold stability, and missing-gap flags. Avoid treating smoother motion as better signing.

The strongest initially proven improvement was preservation of the signer-derived wrist target through arm retargeting. The continued work below addresses newly observed hand identity failures and expands the audit sample. Full sign-language motion fidelity remains unvalidated.

The preferred avatar-independent training and review output is now `data/processed/canonical_motion_v2/<GLOSS>/<VIDEO>_canonical_v2.npz`. It is assembled from the identity-corrected landmarks. The earlier `motion_v2/` and `motion_v2_eval/` files remain comparison baselines.

## Continued work: extraction, hand identity, orientation, and nonmanual data

### Additional evaluation videos

Six first recordings from FORGET, GUM, HEAR, MIX, START, and TALKING were extracted into `data/landmarks_v2_eval/` with overlays in `data/processed/overlays_v2_eval/`. `scripts/extract_landmarks.py` now accepts `--landmark-root` and `--overlay-root` and refuses to overwrite an existing output. The extraction still uses the legacy per-frame MediaPipe handedness labels and OpenCV timestamps; its output is an observation, not a corrected training label. The v2 arm builder used `configs/motion_v2_eval.json` to process these videos separately. That first extension covered **28 recordings, nine glosses, and 3,809 frames**. The later sweep extracted `video01` from all 51 gloss directories. The corrected pipeline and canonical output now cover **70 distinct recordings, 51 glosses, and 7,541 frames** (the original 20 LOVE recordings plus one first recording for each of the other 50 glosses). Signer IDs are unavailable, so this is not a signer-held-out evaluation.

### Identity correction is upstream of orientation

The first expanded cross-gloss audit found a clear detection-stage failure. On GUM/video01, when only one hand was detected, the legacy extractor alternated its label between left and right. At frame 13 the hand marked “left” was 583.5 pixels from the pose left wrist, while it sat near the pose right wrist. The old warning only compared assignments when **both** hands were detected, so it missed this case.

`src/hand_identity.py` scores each detected wrist against both pose wrists and a short-term predicted position, measured in shoulder widths. The cost weights are 1.0 for pose distance, 0.75 for temporal distance, and 0.10 for disagreement with MediaPipe's label. These weights make a large geometric mismatch dominate a label while continuity helps during crossings. The temporal term is omitted after a 200 ms gap. `scripts/correct_hand_identity_v2.py` writes corrected arrays plus all original hand arrays under `*_raw` keys to `data/landmarks_v2_corrected/`, with changed-frame, ambiguity, margin, and source-label provenance. It does not alter the raw extraction. On GUM/video01, five frames changed; its left-hand pose-wrist 95th-percentile image difference fell from **0.506 to 0.017** in normalized image units. Across all 70 processed recordings, 69 frames changed. This is a pose-assisted assignment, so a wrong pose wrist can still lead to a wrong correction; check ambiguous frames and crossings manually.

`scripts/render_motion_v2_audit.py` creates a four-panel MP4: source video, raw 2D landmarks, corrected 2D landmarks, and avatar-space arm targets with identity and orientation diagnostics. `data/quality_reports/motion_v2_audit/GUM/video01_audit.mp4` and the LOVE counterpart were rendered. The GUM frame-13 panel visibly shows the mislabeled moving hand and its corrected side. Avatar-space axes are explicitly separate from image-space pixel distances. The main frontend remains the VRM visual comparison tool.

### Calibrated candidate wrist and finger orientation

`src/projection_alignment.py` fits a weak-perspective orthographic projection from pose-world points to 2D pose pixels and from hand-world points to 2D hand pixels. It estimates a proper rotation for each fit and records pixel residuals and projection anisotropy. A robust mean pose-to-camera rotation is shared across a recording. The hand-to-avatar rotation is derived through the **common image frame**, so no pose-world/hand-world translation or shared origin is assumed. Absolute hand depth is still unknown. The acceptance screen requires the hand projection's 95th-percentile error to be at most 15% of the hand's image span and anisotropy at most 1.5; these are measured quality screens, not model confidence scores or proof of true 3D orientation. The results and per-frame bases are in `data/processed/hand_orientation_v2_corrected/` and its report directory. Median acceptance across the 70 recordings and two sides is **91.5%**.

`src/rotation_math.py` implements proper rotation, direction alignment, XYZW quaternion conversion, and sign continuity with NumPy. `scripts/retarget_hands_v2.py` reads the avatar's actual hand and finger rest hierarchy. It computes a wrist rotation from the fitted palm basis and relative finger-bone rotations from MediaPipe hand-local segment directions. Missing or screened-out frames remain NaN. The rotations are candidate VRM local quaternions under `data/processed/hand_retarget_v2_corrected/`. The direction residual is near zero by construction, so it only validates the conversion algebra; it does not establish fingertip position accuracy or anatomical plausibility. Finger lengths and proximal base locations differ between signer and avatar, and shortest-arc rotations can introduce twist. On GUM/video01, the left wrist-rotation jumps over 60° between consecutive accepted frames fell from eight before identity correction to zero after; its 95th-percentile jump fell from about 113° to 7°. Large rotations elsewhere remain flagged in the report for review rather than smoothed away.

### Face and head channels

`configs/motion_v2_corrected.json` rebuilds the arm and local-hand stage from `data/landmarks_v2_corrected/` into `data/processed/motion_v2_corrected/`. Arm positions are unchanged by hand relabeling; hand-local arrays and identity provenance now match the corrected observations. `scripts/assemble_canonical_motion_v2.py` combines the corrected motion, fitted hand orientation, and available face data into an avatar-independent NPZ for all 70 processed recordings. Each file contains torso-relative pose and wrists, one per-recording body and hand scale, hand-local geometry in meters and normalized hand units, palm axes in torso coordinates, finger bend angles, image-space wrist observations, validity/estimation and identity masks, face image XY and raw blendshapes where available, timestamps, and source metadata. **No VRM quaternions are stored in this canonical representation.** Recordings without face extraction have NaN face coordinates, false face validity, and an empty blendshape table. The hand scale is a video median, so each frame keeps its original relative size.

The initial full-frame face task found no faces in the sampled LOVE/video01 and TOUCH/video01, despite visible faces; it detected GUM/video01 throughout. A pose-guided crop experiment detected faces in every frame of the first recording of **all 51 tested glosses**. `scripts/extract_face_roi_v2.py` writes the crop box, crop-local landmarks, mapped full-image XY positions, facial transform, 52 blendshape scores where returned, validity, and crop-reuse flags under `data/processed/face_roi_v2/`. Sample LOVE, TOUCH, and GUM overlays were visually checked: landmarks lie on the face. Detection rate alone does not establish landmark accuracy, and this was tested on one first recording per gloss, not every video. The crop is derived from pose ears and nose, so face detection depends on pose availability. The facial transformation matrix is in the cropped face model's metric camera frame; its translation is **not** a global pose-world position.

`scripts/build_nonmanual_v2.py` saves full-image face XY, blendshapes, a relative head rotation candidate, and torso orientation deltas in `data/processed/nonmanual_v2/`. The head reference is the recording's mean valid facial rotation; missing frames stay NaN. A head quaternion is previewed as a candidate. Face blendshapes are retained as separate avatar-independent channels and are **not applied** to the VRM. The base head preview leaves the torso unchanged. Facial expression mappings to this avatar have not been calibrated.

`scripts/retarget_torso_v2.py` adds a separate **experimental** VRM chest rotation for the 51 first recordings with nonmanual data. It rotates the existing arm targets around the avatar's chest rest position and compensates the head-local quaternion for the parent chest rotation, so the relative face-derived head movement is not applied twice. The arm bone-local quaternions remain the same under this rigid parent rotation. This models torso orientation only; source torso translation and avatar chest deformation are not inferred. The outputs are in `data/processed/torso_retarget_v2/`, with a separate `?torso=1` frontend preview. Its rotation is based on the pose torso frame and a per-recording mean reference, so human visual review is required before using it as an animation or training label.

`scripts/validate_vrm_fk_v2.py` applies the emitted chest and arm local quaternions through the actual glTF node hierarchy and compares rendered bone-node positions with the rotated targets. Across the 51 torso retarget outputs, maximum wrist-target error is below **0.000025 cm** and maximum head-orientation compensation error is about **0.000002°**. This confirms the hierarchy math and target preservation, not that the source-video 3D estimate is correct. The per-recording results are under `data/quality_reports/fk_torso_v2/`.

### Current evaluation and files

Run `python -m scripts.evaluate_motion_v2` to combine the versioned stage reports. `data/quality_reports/motion_v2_cross_gloss/summary.json`, `by_gloss.csv`, `recordings.csv`, and `review_queue.csv` contain the current 70-recording results: 51 glosses, 7,541 frames, 69 identity-corrected frames, median hand-orientation acceptance 91.5%, 51 crop-face recordings with median detection rate 100%, and 17 recordings flagged for visual review. The review queue uses heuristic cutoffs: below 60% orientation acceptance, at least three wrist rotations over 60 degrees, below 75% hand detection, or below 90% face detection. Review flags are not accuracy labels. These are internal consistency and detection metrics, **not independent ground-truth accuracy**. The latest full test run passed all 37 tests. The frontend TypeScript and Vite build passed. Automated headless browser rendering was blocked by the local Chrome GPU process, so the VRM preview still needs human visual inspection.

Created or changed files in this continuation: `src/hand_identity.py` (pose/temporal hand assignment), `scripts/correct_hand_identity_v2.py` (versioned corrected data), `src/projection_alignment.py` and `scripts/build_hand_orientation_v2.py` (image-frame calibration), `src/rotation_math.py` and `scripts/retarget_hands_v2.py` (candidate VRM wrist/finger rotations), `scripts/extract_face_roi_v2.py` and `scripts/build_nonmanual_v2.py` (nonmanual observations/candidates), `scripts/retarget_torso_v2.py` and `scripts/validate_vrm_fk_v2.py` (chest/head preview and actual-hierarchy FK check), `scripts/assemble_canonical_motion_v2.py` (avatar-independent combined representation), `scripts/render_motion_v2_audit.py` (visual diagnostics), `scripts/evaluate_motion_v2.py` (cross-gloss report), `scripts/export_motion_v2_preview.py` and `frontend/src/App.tsx` (selectable preview), `frontend/README.md` and this document (run instructions), and the matching `tests/test_*v2.py` files (synthetic checks). Existing stage output files remain in their original locations.

`configs/reconstruction_v2.json` centralizes the identity weights, prediction horizon, ambiguity margin, orientation fit screens, and pose-guided face crop size. The defaults are recorded in the versioned reports and should be changed only with a new output directory and a held-out evaluation. The `.gitignore` additions keep generated evaluation landmarks, face data, and preview source videos out of version control. The configuration thresholds are practical review screens selected from the current sample distributions, not calibrated probabilities.

### Hand orientation correction after visual review

The synchronized SLOW preview exposed a serious orientation error. The v2 hand mapping used the pose-camera and hand-camera fits but skipped the current pose-world to torso-frame rotation. On sampled recordings that omitted rotation is near 180 degrees, so v2 palm and finger previews should not be treated as accurate. `scripts/build_hand_orientation_v2.py --frame-alignment torso` writes corrected candidate orientations to `data/processed/hand_orientation_v3_torso/`; `scripts/retarget_hands_v2.py --local-finger-fallback` then writes `data/processed/hand_retarget_v3_localshape/`. The new `?hands=3` preview isolates arm and hand motion, without chest/head candidates. It returns invalid wrist rotations to rest and omits wrist rotation on sides with under 60% accepted frames. Finger shape still follows observed wrist-local geometry when global palm orientation fails; missing hand observations remain missing. This prevents stale rotations from being displayed as observed motion but does not solve anatomical finger constraints or unknown monocular depth. Visual and linguistic validation remains required.

The frontend now applies frame zero as soon as a preview loads. Its **Start pose** button returns to frame zero of the recording; the former rest-pose action showed the avatar's T-pose against the first source frame.

The original avatar-independent `canonical_motion_v2/` files already included the pose-world to torso-frame conversion. Applying the corrected avatar mapping to the canonical assembler initially duplicated that rotation; this was corrected and the rebuilt candidate matched the original canonical hand axes to within about 6e-8. The redundant candidate files were removed. The VRM hand preview and hand retarget outputs are the parts that needed the mapping correction.

`data/quality_reports/motion_v3_cross_gloss/` is the separate report for corrected wrist rotations and the local finger-shape fallback: 70 recordings, median finger-shape availability 97.3% across sides, and 16 recordings flagged for review. Finger-shape availability means usable detected geometry; it is not a measure of anatomical or linguistic accuracy. In SLOW/video01 the left wrist orientation is accepted in 24 of 101 frames, but local finger shape is available in 97 of 101. The viewer omits the low-coverage wrist rotation while preserving the observed finger changes.

The v4 image-aligned hand candidate addresses a different failure: in LOVE and LAUGH the detected image landmarks track the visible fingers, but MediaPipe hand-world geometry does not consistently project onto them. `scripts/retarget_hands_v2.py --image-aligned` uses visible hand x/y, retains estimated camera depth, and fits the avatar's actual palm roots to image landmarks. It writes versioned results to `data/processed/hand_retarget_v4_palm/` without changing v3. On LOVE/video01, the projected avatar finger-joint median error fell from 2.6 to 0.6 cm on the left and 2.9 to 0.4 cm on the right. On LAUGH/video01, the right fell from 2.4 to 0.5 cm; the left has 100 usable wrist frames rather than 21, with a 1.0 cm median projected error. These are image-plane geometry checks, not evidence that depth, palm facing, or sign meaning is correct. Across all 70 recordings the candidate has 68 wrist-rotation jumps above 60 degrees, so inspect other glosses individually before using v4 as training data.

### Reproduction from the repository root

To generate the expanded first-video observation set from the raw dataset, run this once (existing files are checked and never overwritten):

```powershell
Get-ChildItem dataset\raw -Directory | ForEach-Object {
    $video = Join-Path $_.FullName 'video01.mp4'
    if (Test-Path $video) {
        .\.venv\Scripts\python.exe scripts\extract_landmarks.py --video $video --landmark-root data\landmarks_v2_eval --overlay-root data\processed\overlays_v2_eval
    }
}
```

Then run the corrected reconstruction and reports:

```powershell
.\.venv\Scripts\python.exe -m scripts.correct_hand_identity_v2
.\.venv\Scripts\python.exe scripts\build_motion_v2.py --config configs\motion_v2_corrected.json
.\.venv\Scripts\python.exe -m scripts.build_hand_orientation_v2
.\.venv\Scripts\python.exe -m scripts.retarget_hands_v2
.\.venv\Scripts\python.exe scripts\extract_face_roi_v2.py
.\.venv\Scripts\python.exe -m scripts.build_nonmanual_v2
.\.venv\Scripts\python.exe -m scripts.retarget_torso_v2
.\.venv\Scripts\python.exe -m scripts.validate_vrm_fk_v2
.\.venv\Scripts\python.exe -m scripts.assemble_canonical_motion_v2
.\.venv\Scripts\python.exe -m scripts.evaluate_motion_v2
```

To regenerate the isolated hand correction, use:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_hand_orientation_v2 --frame-alignment torso --output-root data\processed\hand_orientation_v3_torso --report-root data\quality_reports\hand_orientation_v3_torso
.\.venv\Scripts\python.exe -m scripts.retarget_hands_v2 --orientation-root data\processed\hand_orientation_v3_torso --local-finger-fallback --output-root data\processed\hand_retarget_v3_localshape --report-root data\quality_reports\hand_retarget_v3_localshape
.\.venv\Scripts\python.exe -m scripts.evaluate_motion_v2 --orientation-stage hand_orientation_v3_torso --hand-stage hand_retarget_v3_localshape --output-stage motion_v3_cross_gloss
```

To regenerate the separate image-aligned candidate, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.retarget_hands_v2 --orientation-root data\processed\hand_orientation_v3_torso --image-aligned --output-root data\processed\hand_retarget_v4_palm --report-root data\quality_reports\hand_retarget_v4_palm
.\.venv\Scripts\python.exe -m scripts.export_motion_v2_preview --input data\processed\motion_v2_corrected\LOVE\video01_motion_v2.npz --hand-retarget data\processed\hand_retarget_v4_palm\LOVE\video01_hand_retarget_v2.npz --public-root frontend\public\previews_image_aligned_v4 --min-hand-valid-rate 0.6
```

See `frontend/README.md` for the synchronized source/VRM preview URLs and export command. Repeat runs verify or reuse versioned outputs rather than changing raw data.

### Full dataset v4 run

The raw dataset has 1,020 videos. The earlier cross-gloss evaluation covered 70 recordings. To extract the remaining recordings into a separate, resumable root without creating overlay videos, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.extract_remaining_landmarks_v4 --workers 4
```

After extraction finishes, run the remaining stages and export a browsable preview for every successful recording:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_full_v4.ps1
```

The pipeline keeps the existing 70 corrected recordings, processes new recordings in versioned v4 roots, and writes final hand tracks to `data/processed/hand_retarget_v4_full/`. The preview exporter hard-links source videos where possible to avoid a second video copy. Check stage reports for recordings that cannot be reconstructed; a created output is a candidate for review, not proof of BdSL fidelity.

The completed run produced corrected landmarks, arm motion, orientation, hand tracks, and previews for all 1,020 videos, with no stage errors. `data/quality_reports/v4_full_summary/summary.json` records the counts and `review_queue.csv` lists 577 recordings flagged for review. Of those, 566 have at least one wrist rotation jump above 60 degrees; the full run has 1,260 such jumps. This output is available for inspection across the dataset, but the flagged tracks require visual review before training or final animation use.
