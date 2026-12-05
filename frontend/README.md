# BdSL VRM arm viewer

## Current dataset review

Open `http://127.0.0.1:5174/` to inspect the v4 extraction across all 1,020 recordings. Search for a gloss or video, select a recording, and compare the source video with the avatar. The screen supports synchronized play and scrub, frame stepping, slow playback, front and side camera views, and a close hand view. The inspection panel shows hand availability, wrist jumps, and arm-target measurements. Use **Needs review only** to focus on flagged recordings.

Run the main frontend from this directory:

```powershell
npm install
npm run dev -- --host 127.0.0.1 --port 5174
```

The review screen uses `public/avatar.vrm` and `public/previews_stabilized_v5/`. It defaults to LOVE/video01, then loads the selected recording's source video, motion, diagnostics, and quality report. Use **Stabilized v5** and **Earlier v4** to compare the same recording. The quality badge is based on the v4 review report; the jump counts show v4 and v5 separately.

The v5 candidate repairs abrupt wrist rotations next to tracking errors and smooths local wrist and finger rotations during detected holds. Regenerate it and its previews from the repository root with:

```powershell
.\.venv\Scripts\python.exe -m scripts.stabilize_hands_v5
.\.venv\Scripts\python.exe -m scripts.export_full_v4_previews --hand-root data\processed\hand_retarget_v5_stabilized --public-root frontend\public\previews_stabilized_v5
```

The candidate uses temporal motion cues only. It cannot determine the true palm side when the source detector keeps an incorrect orientation for many frames, and it does not correct arm position or monocular depth. Check palm facing from the front and side views before using the result for training.

The viewer now fills missing quaternion frames for playback: short gaps interpolate between tracked poses, and longer gaps hold the last pose before blending into the next one. The **AT THIS FRAME** indicators still show which frames were actually tracked. This fixes the visible snap to rest during missing hand frames without claiming those frames were measured.

For the separate ExMR body-and-hand model candidate, see [the ExMR upgrade guide](../docs/exmr_model_upgrade.md). When an ExMR result has been imported for a recording, an **ExMR model** comparison button appears in the viewer.

For the downloaded LOVE/video02 BVH, open `http://127.0.0.1:5174/?preview=LOVE/video02&hands=8`. **BVH full avatar** animates the VRM body and fingers directly from the 3D motion files. This view has no source-video panel or video dependency.

## Review a v2 recording against its source video

From the repository root, export one already built v2 recording:

```powershell
.\.venv\Scripts\python.exe scripts\export_motion_v2_preview.py --input data\processed\motion_v2\LOVE\video01_motion_v2.npz
```

This creates a review-only copy of its source video, arm-motion JSON, and IK targets under `frontend/public/previews/LOVE/video01/`. From `frontend/`, run `npm run dev` and open the Vite URL with `?preview=LOVE/video01` appended, for example `http://localhost:5173/?preview=LOVE/video01`. The source video appears alongside the avatar. Play and use the shared timeline to pause and compare positions frame by frame. The base URL without `preview` still shows the old experimental motion. For another recording, export its v2 NPZ and use its gloss/video in the URL.

The v2 preview applies upper and lower arm rotations only. Hand, finger, head, and torso motion are not yet retargeted. The source-to-avatar orientation is still a candidate mapping, so visual differences may reveal remaining coordinate errors. `window.inspectIKError(timeInSeconds)` compares the avatar's rendered elbow and wrist against the selected motion's IK targets.

For the identity-corrected hand and experimental head preview, open `http://127.0.0.1:5173/?preview=LOVE/video01&hands=2&full=1`. The same preview is exported for `GUM/video01` and `TOUCH/video01`. The `hands=1` variant retains the earlier uncorrected hand result for comparison. The source and avatar share a timeline; the panel reports whether each hand orientation and face frame is available. Finger and head rotations are candidates. Face blendshapes and torso motion are saved in the v2 intermediate files but are not applied to the avatar.

For an additional **experimental torso rotation** comparison, open `http://127.0.0.1:5173/?preview=LOVE/video01&hands=2&full=1&torso=1` (also exported for GUM and TOUCH). This rotates the VRM chest and adjusts the head-local rotation so head orientation is not counted twice; the debug IK targets rotate with the torso. Compare this with the `full=1` preview before accepting the torso result. Facial blendshapes are still retained as data, not animated.

For visual triage, `data/quality_reports/motion_v3_cross_gloss/review_queue.csv` lists 16 recordings with weak hand orientation fits or rotation jumps. LAUGH, SLOW, and TRAVEL `video01` have torso previews already exported; use `?preview=LAUGH/video01&hands=2&full=1&torso=1` (or replace LAUGH with SLOW or TRAVEL). The first two have four-panel audit videos under `data/quality_reports/motion_v2_audit/LAUGH/` and `TRAVEL/`. Review the source and avatar motion together before accepting any candidate as training data.

**Correction under review:** The older `hands=2` and `torso=1` hand previews omitted the pose-world to torso-frame rotation when orienting the hand. This can turn palms and fingers by nearly 180 degrees. Compare the isolated correction with `?preview=SLOW/video01&hands=3` (also exported for LAUGH, TRAVEL, LOVE, and GUM). This version uses `data/processed/hand_orientation_v3_torso/` and `hand_retarget_v3_localshape/`, leaves torso/head rotation off, and returns missing wrist rotations to rest. If a side has less than 60% accepted orientation frames, its wrist rotation track is omitted; finger movement still follows observed hand-local geometry. These are still experimental hand rotations, not validated BdSL motion.

For LOVE and LAUGH, compare `http://127.0.0.1:5174/?preview=LOVE/video01&hands=4` and `http://127.0.0.1:5174/?preview=LAUGH/video01&hands=4` with the corresponding `hands=3` URLs. The `hands=4` candidate fits the avatar's palm joints to the detected image landmarks and drives fingers from their visible positions. It retains estimated monocular depth, so inspect palm facing and finger bends from more than one camera angle. SLOW, GUM, and TRAVEL `video01` are also exported for comparison. The new candidate is under review and has not replaced the v3 files.

The `hands=4` viewer shows a **Recording** field for all 1,020 videos. Type a gloss/video name from its suggestions and select **Open**. The list comes from `public/previews_image_aligned_v4/index.json`. Preview videos are same-volume hard links to the source recordings, so exporting every recording does not duplicate the video bytes. `data/quality_reports/v4_full_summary/review_queue.csv` identifies recordings with weak wrist coverage or rotation jumps.

To export another full preview from the repository root, supply the matching arm, hand, and nonmanual NPZ files:

```powershell
.\.venv\Scripts\python.exe scripts\export_motion_v2_preview.py --input data\processed\motion_v2_corrected\GUM\video01_motion_v2.npz --hand-retarget data\processed\hand_retarget_v2_corrected\GUM\video01_hand_retarget_v2.npz --nonmanual data\processed\nonmanual_v2\GUM\video01_nonmanual_v2.npz --public-root frontend\public\previews_full_v2
```

The viewer also loads `public/ik_debug.json`. To compare the current avatar pose with the nearest IK target frame, pause or scrub to a time and run `window.inspectIKError(timeInSeconds)` in the browser console. The targets assume the avatar remains in its original world placement.

To regenerate the motion JSON after rebuilding the arm rotations, run this from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/export_vrm_rotations.py --input data/processed/vrm_rotations/LOVE/video01_arm_rotations.npz --output frontend/public/motion.json
```
