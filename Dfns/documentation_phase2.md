# OnuRonon — BdSL Gloss-to-Animation
## Phase 2: Canonical 3D Motion, Kinematic Constraints, VRM Rig Inspection and Arm Retargeting

**Document:** `documentation_phase2.md`  
**Prepared:** 27 November 2026  
**Project:** OnuRonon — Bangla Sign Language (BdSL) Gloss-to-Animation  
**Repository:** `E:\SPL-02\bdsl-g2motion`  
**Development environment:** Windows PowerShell, Python 3.13.15 in `.venv`, NumPy/SciPy/Matplotlib, MediaPipe outputs from Phase 1, FFmpeg for video rendering, Node.js/npm/Vite/Three.js/`@pixiv/three-vrm` for browser playback.  
**Initial test case:** `LOVE/video01.mp4` (118 frames).  
**Purpose:** Technical implementation log and project-defense reference.

> **Evidence and status convention.** **Verified** means a successful command result was supplied during development. **Generated, not yet visually validated** means a file or dev server was reported as created/running, but visual motion accuracy was not established. **Designed / run not confirmed** means code and execution instructions were provided, but no successful output was shown. **Candidate** means the mathematics is exploratory and is not a validated animation/linguistic solution. The document does not claim that any generative model was trained in Phase 2.

---

## 1. Executive summary

Phase 1 converted word-level BdSL video into timestamped MediaPipe body and hand landmarks, tracked missing observations, generated overlays, performed automatic and manual QC, and interpolated only short missing runs while preserving provenance. Phase 2 investigated how to transform those observations into a usable intermediate 3D motion representation and, ultimately, drive a specific VRM 1.0 avatar.

The most significant Phase 2 activities were:

1. Diagnosing **why separately estimated hand and pose world coordinates cannot be merged by translation alone**.
2. Experimenting with rigid and similarity alignment, then rejecting unconstrained per-frame resizing of hands as a final solution.
3. Building a **wrist-centered, palm-local, scale-independent hand representation**.
4. Building a **shoulder-centered, torso-local upper-body representation** with one fixed video-level shoulder-width scale.
5. Rendering and validating canonical skeleton motion and measuring physical consistency.
6. Creating a **candidate** fixed-forearm-length correction, and quantifying its effect on wrist location.
7. Inspecting the selected VRM avatar's humanoid mapping, rest transforms, hierarchy, and actual limb lengths.
8. Generating initial shoulder–elbow–wrist targets, proposing a source-to-avatar axis calibration, and designing a first raw-bone quaternion animation export/viewer.

**Critical outcome:** Phase 2 has produced a mathematical and software path toward avatar animation, but the coordinate calibration, elbow twist, actual avatar playback, hand articulation, and sign-language fidelity have **not** been independently validated yet.

---

## 2. Input from Phase 1 and the overall pipeline

### 2.1 Input files

The initial source video is `dataset/raw/LOVE/video01.mp4`, previously processed into:

- `data/landmarks/LOVE/video01_landmarks.npz`: full frame-by-frame pose/hand landmarks, validity flags, timestamps, metadata.
- `data/processed/overlays/LOVE/video01_overlay.mp4`: tracked overlay for visual inspection.
- `data/cleaned_motion/LOVE/video01_cleaned.npz`: original arrays plus conservatively interpolated 1–2-frame internal gaps and usable/interpolated masks.

Phase 1 batch processing for `LOVE` covered 20 videos. Short-gap interpolation over those 20 videos reported:

| Item | Batch result |
|---|---:|
| Pose frames interpolated | 0 |
| Left-hand frames interpolated | 21 |
| Right-hand frames interpolated | 53 |
| Pose frames still unusable | 0 |
| Left-hand frames still unusable | 105 |
| Right-hand frames still unusable | 89 |

These counts are **frame/stream observations**, not numbers of unique timestamps across videos, and should not be interpreted as complete motion fidelity metrics. Long or boundary gaps remained missing rather than being fabricated.

### 2.2 Phase 2 data flow

```text
BdSL video (Phase 1)
    ↓
Pose world + Hand world landmarks
    ↓
Short-gap-cleaned arrays and validity/provenance masks
    ↓
Alignment diagnosis: translation / rigid / similarity
    ↓
Palm-local canonical hands  +  torso-local canonical body
    ↓
Combined canonical motion representation
    ↓
3D skeleton rendering and kinematic validation
    ↓
Candidate fixed-forearm correction + visual comparison
    ↓
VRM 1.0 avatar rig inspection and rest pose
    ↓
Arm geometry analysis and fixed-length arm targets
    ↓
Candidate source-to-VRM coordinate calibration
    ↓
Candidate raw-bone local rotation tracks
    ↓
Prototype Three.js / three-vrm player (visual validation pending)
```

### 2.3 Why this work precedes generative ML training

A future gloss-conditioned motion generator needs consistent motion features and a reproducible motion-to-avatar mapping. If coordinates jump, hands change apparent size, or left/right axes are confused, a model can learn tracking artifacts instead of signs. Phase 2 is **representation engineering and kinematic preprocessing, not neural-model training**. The measured and experimental techniques here may become training-data preprocessing, conditioning, normalization, or inference-time retargeting later.

---

## 3. Experiment A — Wrist-only attachment of detailed hands

### 3.1 Problem

MediaPipe's **Pose world** and **Hand world** coordinates come from separately estimated landmark systems. Pose world coordinates are body-centered (around hip midpoint), whereas hand world coordinates are hand-centered (around hand geometric center). Although both are expressed using metric-like values, one must not assume identical scale, axis conventions, or orientation under independent estimation.

### 3.2 First candidate: subtract the hand wrist and add the pose wrist

For hand landmark \(H_j\), hand-wrist landmark \(H_0\), and Pose wrist \(P_w\), the translation-only attachment was:

\[
H^{\mathrm{local}}_j = H_j-H_0,
\qquad
\widetilde H_j=P_w+H^{\mathrm{local}}_j.
\]

This guarantees \(\widetilde H_0=P_w\) if all coordinates are valid, but **does not solve relative rotation, scale, or estimator inconsistency**.

The diagnostic compared the attached detailed hand's thumb tip, index tip, and little-finger tip with Pose's coarser thumb/index/pinky landmarks. Those Pose points are rough proxies rather than precise ground truth.

### 3.3 Script

**`scripts/build_wrist_anchored_hands.py`** — implemented as a candidate alignment diagnostic; wrote wrist-local and wrist-anchored 21-point hand arrays, per-frame attachment error, and method metadata. It retained the existing cleaned data keys.

Command:

```powershell
python scripts\build_wrist_anchored_hands.py `
    --input "data\cleaned_motion\LOVE\video01_cleaned.npz"
```

**Verified generated output:**

`data/processed/aligned_hands/LOVE/video01_wrist_aligned.npz`

### 3.4 Verified results

| Statistic | Left hand | Right hand |
|---|---:|---:|
| Frames compared | 118 | 118 |
| Median attachment error | 7.15 cm | 7.66 cm |
| Mean attachment error | 7.13 cm | 7.57 cm |
| 90th percentile error | 8.07 cm | 7.98 cm |
| Maximum error | 8.64 cm | 8.68 cm |

**Interpretation:** wrist translation aligns an origin but is insufficient as a final detailed-hand-to-body mapping. Note that the later alignment diagnostic reported a *different translation-error statistic* because it used **four correspondences including the wrist**, whereas this script averaged over **three fingertip correspondences**; the two metrics should not be compared as if identical.

---

## 4. Experiment B — Rigid and similarity alignment diagnosis

### 4.1 Mathematical question

Is the mismatch mainly caused by orientation or also by scale?

A rigid transform models:

\[
\widehat{Y}_i=RX_i+t, \qquad R^TR=I,\quad \det R=+1.
\]

A similarity transform adds one scalar:

\[
\widehat{Y}_i=sRX_i+t.
\]

Here \(X_i\) are corresponding Hand Landmarker points and \(Y_i\) are coarse Pose points (wrist, thumb, index and pinky on each side). In this experiment, they were fitted **separately for each frame** and interpreted strictly as diagnostics.

### 4.2 Kabsch/SVD rigid alignment

For matched \(N\times 3\) point matrices \(X,Y\):

1. Compute centroids \(\bar X\), \(\bar Y\).
2. Center them: \(X_c=X-\bar X\), \(Y_c=Y-\bar Y\).
3. Compute cross-covariance \(H=X_c^TY_c\).
4. Decompose \(H=U\Sigma V^T\).
5. Construct proper rotation \(R=V\operatorname{diag}(1,1,\det(VU^T))U^T\) (for column-vector convention).
6. Recover translation \(t=\bar Y-R\bar X\).

The actual script uses row-vector arrays (`X @ R.T`) consistently.

### 4.3 Similarity scale

Given centered and rigidly rotated point sets, the least-squares uniform scale is:

\[
s=\frac{\sum_i (RX_{c,i})\cdot Y_{c,i}}
         {\sum_i\|RX_{c,i}\|^2}.
\]

This **minimizes point-fit error**; it does **not** establish a physically correct hand size.

### 4.4 Script, command, output

**`scripts/diagnose_hand_alignment.py`** — compared translation-only, Kabsch rigid, and similarity fits; saved candidate transformed full hands, fitted scales and residual arrays for inspection.

```powershell
python scripts\diagnose_hand_alignment.py `
    --input "data\cleaned_motion\LOVE\video01_cleaned.npz"
```

**Verified output:** `data/processed/alignment_diagnostics/LOVE/video01_alignment_test.npz`.

### 4.5 Verified measurements

| Metric, median | Left | Right |
|---|---:|---:|
| Translation-only fit error | 5.36 cm | 5.74 cm |
| Rigid fit error | 3.58 cm | 3.39 cm |
| Similarity fit error | 2.09 cm | 1.77 cm |
| Similarity-fitted scale | 0.368 | 0.328 |

Other observed similarity scale statistics:

| Statistic | Left | Right |
|---|---:|---:|
| Mean | 0.385 | 0.334 |
| Minimum | 0.310 | 0.252 |
| Maximum | 0.659 | 0.562 |

**Decision:** Rotation helps, but the fit still shows significant residual mismatch; similarity fitting only helps by shrinking the hand to roughly one-third of its original estimated size. Such per-frame scale changes would cause visible hand-size pulsation. It was therefore **rejected as the final retargeting scheme**. Coarse pose fingertips should not be treated as exact metric calibration targets for the detailed hand estimator.

---

## 5. Experiment C — Canonical palm-local hand representation

### 5.1 Design principle

Separate:

- **wrist position:** where the hand is in global body space;
- **palm orientation:** direction the hand faces;
- **finger shape/articulation:** configuration relative to the palm;
- **hand size:** supplied ultimately by the fixed avatar rig.

This reduces unwanted dependence on the camera, source person's physical hand size, and MediaPipe's independently estimated body scale.

### 5.2 Coordinate construction

For 21 hand points \(H_j\), use these MediaPipe Hand landmark indices:

| Index | Landmark |
|---:|---|
| 0 | Wrist |
| 5 | Index MCP (knuckle) |
| 9 | Middle MCP |
| 17 | Little-finger MCP |

First center at the wrist:

\[
C_j=H_j-H_0.
\]

Define the palm's lateral axis:

\[
\mathbf x=\operatorname{normalize}(C_5-C_{17}).
\]

Define a provisional wrist-to-middle-MCP direction:

\[
\mathbf y_0=\operatorname{normalize}(C_9).
\]

Then orthogonalize:

\[
\mathbf z=\operatorname{normalize}(\mathbf x\times\mathbf y_0),
\qquad
\mathbf y=\operatorname{normalize}(\mathbf z\times\mathbf x).
\]

Form the orthonormal basis \(B=[\mathbf x\ \mathbf y\ \mathbf z]\) as columns. With row vectors, palm-local coordinates are:

\[
C^{\mathrm{palm}}_j=C_j B.
\]

An initial hand-size statistic was defined:

\[
\ell_{\mathrm{palm}}=
\frac{\|C_9\|+\|C_5-C_{17}\|}{2}.
\]

The normalized representation is:

\[
H^{\mathrm{canonical}}_j=\frac{C^{\mathrm{palm}}_j}{\ell_{\mathrm{palm}}}.
\]

**Caveat:** the implementation computes a separate palm scale on each frame to normalize the *features*, and also records it as a diagnostic. This is **not the same as changing the avatar's physical hand size per frame**. For final retargeting, avoid varying target bone lengths; use fixed avatar geometry and monitor noisy basis/scale changes.

Degenerate or missing frames are marked invalid, not replaced with zero pose.

### 5.3 Script and run

**`scripts/build_canonical_hands.py`** — converted cleaned hand world points into wrist-centered, palm-oriented, normalized finger-coordinate arrays; stored palm-basis rotations, scale estimates and validity masks.

```powershell
python scripts\build_canonical_hands.py `
    --input "data\cleaned_motion\LOVE\video01_cleaned.npz"
```

**Verified output:** `data/processed/canonical_hands/LOVE/video01_canonical_hands.npz`.

### 5.4 Verified measurements

| Scale statistic | Left palm | Right palm |
|---|---:|---:|
| Valid frames | 118/118 | 118/118 |
| Median | 6.66 cm | 7.75 cm |
| Mean | 6.68 cm | 7.69 cm |
| Minimum | 5.69 cm | 5.15 cm |
| Maximum | 7.89 cm | 8.60 cm |

The canonical point format is `(T,21,3)` per hand; palm basis `(T,3,3)`; palm-scale `(T,)` and validity `(T,)`.

**Interpretation:** A workable first representation was obtained. Differences in the two palms and changing estimated scale still require validation; none of these numbers proves accurate finger articulation or physically correct hand geometry.

---

## 6. Experiment D — Canonical torso-local body motion

### 6.1 Motivation

Body motion should not depend on camera origin or signer size. To prepare for ML and retargeting, normalize the pose relative to a torso-centered coordinate basis and use **one fixed body-scale factor per video** to avoid framewise apparent body pulsing.

### 6.2 Pose landmarks used

| MediaPipe Pose index | Landmark |
|---:|---|
| 11 | Left shoulder |
| 12 | Right shoulder |
| 13 | Left elbow |
| 14 | Right elbow |
| 15 | Left wrist |
| 16 | Right wrist |
| 23 | Left hip |
| 24 | Right hip |

Let shoulder midpoint \(S_c=(P_{11}+P_{12})/2\) and hip midpoint \(H_c=(P_{23}+P_{24})/2\).

Define:

\[
\mathbf x=\operatorname{normalize}(P_{12}-P_{11}),\qquad
\mathbf y_0=\operatorname{normalize}(S_c-H_c),
\]

\[
\mathbf z=\operatorname{normalize}(\mathbf x\times\mathbf y_0),\qquad
\mathbf y=\operatorname{normalize}(\mathbf z\times\mathbf x).
\]

Set torso basis \(B_{torso}=[\mathbf x\ \mathbf y\ \mathbf z]\). For each frame, pose points are projected into torso-local space:

\[
P^{\mathrm{body}}_j=\frac{(P_j-S_c)B_{torso}}{s_{body}},
\]

where \(s_{body}\) is the **median shoulder width over valid frames**:

\[
s_{body}=\operatorname{median}_t\bigl(\|P_{12,t}-P_{11,t}\|\bigr).
\]

### 6.3 Script and run

**`scripts/build_canonical_motion.py`** — combined cleaned pose with canonical hands, checked timestamps match, computed torso basis and shoulder centers, normalized the body, and saved a combined sample. It retains body pose, wrist anchors, hand shapes, palm rotations and scales in separate coordinate representations.

```powershell
python scripts\build_canonical_motion.py `
    --cleaned "data\cleaned_motion\LOVE\video01_cleaned.npz" `
    --hands "data\processed\canonical_hands\LOVE\video01_canonical_hands.npz"
```

**Verified output:** `data/processed/canonical_motion/LOVE/video01_canonical_motion.npz`.

### 6.4 Verified output

```text
Frames: 118
Body scale (median shoulder width): 31.86 cm
Canonical pose valid: 118 / 118
Left canonical hand valid: 118 / 118
Right canonical hand valid: 118 / 118
```

Main saved fields:

| Field | Shape / meaning |
|---|---|
| `pose_body_canonical` | `(118,33,3)` normalized torso-local pose |
| `upper_body_canonical` | `(118,8,3)` selected upper-body points |
| `upper_body_indices`, `upper_body_names` | Selected joints and labels |
| `torso_basis_world` | `(118,3,3)` torso bases |
| `shoulder_center_world`, `hip_center_world` | `(118,3)` body origins |
| `body_scale_m` | Scalar median shoulder width in meters |
| `left_wrist_body`, `right_wrist_body` | `(118,3)` wrist anchors |
| `left_hand_canonical`, `right_hand_canonical` | `(118,21,3)` palm-local geometry |
| `left_palm_rotation`, `right_palm_rotation` | `(118,3,3)` estimated palm bases |
| `left_hand_valid`, `right_hand_valid`, `pose_canonical_valid` | `(118,)` masks |
| `timestamps_ms`, `gloss`, `source_video` | Provenance and timing |

**Critical limitation:** body canonical points and palm canonical points intentionally **do not yet share one global 3D coordinate system**. The palm basis is estimated in its own Hand world space. A validated hand-to-body/world palm orientation is still required before joining and applying the hands to a VRM avatar.

---

## 7. Canonical motion visualization

### 7.1 Purpose

Numerical shape and low detection-error statistics do not establish visually plausible signing. The first visualization plots **three independent synchronized 3D panels**: canonical upper body, left palm-local hand, right palm-local hand. It is specifically not a claim of integrated avatar animation.

### 7.2 Script and command

**`scripts/render_canonical_motion.py`** — Matplotlib `FuncAnimation` with FFmpeg MP4 writer, fixed equal axis limits for each panel, body and hand joint connections, timestamps/frame labels, and hand availability messaging.

```powershell
python scripts\render_canonical_motion.py `
    --input "data\processed\canonical_motion\LOVE\video01_canonical_motion.npz"
```

Target path:

`data/processed/canonical_viz/LOVE/video01_canonical_motion.mp4`

### 7.3 Encountered FFmpeg problem

First attempt printed `Frames: 118`, `Playback FPS: 30.3` then failed with:

```text
FileNotFoundError: [WinError 2] The system cannot find the file specified
```

The failure occurred while Matplotlib's `FFMpegWriter` tried to launch an external FFmpeg executable; **the canonical NPZ loading had succeeded**.

Commands recommended:

```powershell
ffmpeg -version
winget install --id Gyan.FFmpeg -e
where.exe ffmpeg
python -c "import matplotlib.animation as a; print('FFmpeg available:', a.writers.is_available('ffmpeg'))"
```

Restarting the terminal refreshes PATH after installation. An alternative design was `PillowWriter` to produce `.gif` without FFmpeg. The later project proceeded to MP4 comparisons, but **a successful canonical 3-panel render was not separately shown in the record**.

---

## 8. Experiment E — Anatomical plausibility validation

### 8.1 Bone length consistency

Estimated joint positions can change apparent limb lengths even though an actual person's bones do not change length. For each bone with endpoints \(a,b\):

\[
L_t=\|P_{a,t}-P_{b,t}\|.
\]

The diagnostic script reported a coefficient-of-variation-like percentage using **median** in the denominator:

\[
CV_{\mathrm{script}}=100\frac{\operatorname{std}(L)}{\operatorname{median}(L)}.
\]

Strictly, the conventional CV usually uses **mean** as denominator. The script's value should therefore be called *relative length variability normalized by the median*, not a conventional CV without qualification.

### 8.2 Palm rotation stability

For palm-basis matrices \(R_t\), verify orthogonality:

\[
\|R_t^TR_t-I\|_F\approx 0.
\]

Relative angular change:

\[
\Delta R_t=R_{t-1}^TR_t,
\qquad
\Delta\theta_t=\cos^{-1}\left(\frac{\operatorname{tr}(\Delta R_t)-1}{2}\right).
\]

Angles greater than 90° were flagged for inspection; this is a diagnostic threshold, **not a universal sign-language/biomechanical limit**.

### 8.3 Script and run

**`scripts/validate_canonical_motion.py`** — prints bone length variation, largest adjacent-frame elbow/wrist position changes, palm rotation orthogonality and possible large rotation jumps.

```powershell
python scripts\validate_canonical_motion.py `
    --input "data\processed\canonical_motion\LOVE\video01_canonical_motion.npz"
```

### 8.4 Verified measurements

| Bone | Median normalized length | Relative variability |
|---|---:|---:|
| Shoulder-to-shoulder | 1.0000 | 1.91% |
| Left upper arm | 0.7146 | 1.30% |
| Right upper arm | 0.7943 | 1.62% |
| Left forearm | 0.4693 | **10.88%** |
| Right forearm | 0.6087 | **5.33%** |

Largest adjacent-frame body-joint displacement (canonical units):

| Joint | Maximum | Frame | Time |
|---|---:|---:|---:|
| Left elbow | 0.0573 | 114 | 3796 ms |
| Right elbow | 0.0710 | 113 | 3763 ms |
| Left wrist | 0.1682 | 112 | 3730 ms |
| Right wrist | 0.1838 | 113 | 3763 ms |

Palm rotation:

| Metric | Left | Right |
|---|---:|---:|
| Maximum orthogonality error | 0.000000 | 0.000000 |
| Median adjacent-frame rotation | 3.09° | 3.91° |
| Maximum adjacent-frame rotation | 23.52° | 51.14° |
| Frames flagged above 90° | None | None |

**Interpretation:** shoulders and upper arms are comparatively stable, while left forearm length varies significantly. Large wrist changes cluster near the last frames, already associated with post-sign/hand-lowering behavior during Phase 1 inspection. Palm bases are mathematically orthogonal; large rotational artifacts are not evident at the >90° diagnostic level, but stability alone does not prove correct global palm orientation.

---

## 9. Experiment F — Fixed-forearm-length candidate

### 9.1 Motivation

For a target avatar, elbow-to-wrist distance must match the rig's fixed forearm length. A simple baseline fixes the source forearm length to its median while keeping the observed elbow-to-wrist **direction**.

For elbow \(E_t\), wrist \(W_t\), target length \(L\):

\[
\hat{\mathbf d}_t=\frac{W_t-E_t}{\|W_t-E_t\|},
\qquad
W'_t=E_t+L\hat{\mathbf d}_t.
\]

Here \(L=\operatorname{median}_t\|W_t-E_t\|\) is measured for each arm in **canonical units** over the video. This is **not a full IK solution**: it moves the wrist to satisfy the elbow-wrist distance, rather than jointly fitting all joints with spatial and anatomical constraints.

### 9.2 Script and command

**`scripts/constrain_bone_lengths.py`** — computes fixed median left/right forearm lengths; writes `pose_body_constrained`, constrained wrist anchors, target lengths, while preserving canonical pose arrays.

```powershell
python scripts\constrain_bone_lengths.py `
    --input "data\processed\canonical_motion\LOVE\video01_canonical_motion.npz"
```

**Verified output:** `data/processed/constrained_motion/LOVE/video01_constrained.npz`.

### 9.3 Mathematical length verification

A Python REPL check computed the coefficient of variation of constrained elbow–wrist lengths:

```python
import numpy as np

d = np.load("data/processed/constrained_motion/LOVE/video01_constrained.npz")
p = d["pose_body_constrained"]
for name, a, b in [("Left", 13, 15), ("Right", 14, 16)]:
    lengths = np.linalg.norm(p[:, a] - p[:, b], axis=1)
    print(name, "CV:", np.std(lengths) / np.mean(lengths) * 100)
```

Observed:

```text
Left CV: 1.2728467e-05
Right CV: 7.5420267e-06
```

These are approximately **0.0000127%** and **0.00000754%**: negligible floating-point variation, as expected **by construction**. This confirms the mathematical constraint, **not** that the altered wrists preserve the sign correctly.

### 9.4 Wrist displacement impact

Define displacement from original canonical wrists:

\[
\delta_t=\|W'_t-W_t\|,
\qquad
\delta_{t,\mathrm{cm}}=100s_{body}\delta_t.
\]

Here \(s_{body}=0.3186\,\mathrm{m}\) was measured for the video.

Observed:

| Statistic | Left wrist | Right wrist |
|---|---:|---:|
| Mean normalized displacement | 0.023446562 | 0.020969622 |
| Maximum normalized displacement | 0.26473096 | 0.17900111 |
| Mean physical estimate | 0.75 cm | 0.67 cm |
| Max physical estimate | **8.44 cm** | **5.70 cm** |
| Maximum frame | 117 | 116 |

Top observed displacement frames:

**Left:** 117 (8.44 cm), 116 (8.40), 115 (7.45), 114 (6.65), 113 (4.88), 0 (3.92), 1 (3.31), 112 (3.11), 2 (3.04), 3 (2.03).

**Right:** 116 (5.70 cm), 117 (5.36), 115 (4.23), 114 (1.82), 40 (1.67), 35 (1.49), 38 (1.46), 37 (1.40), 39 (1.39), 41 (1.35).

**Interpretation:** the largest edits concentrate at beginning/end; there is a 1.35–1.67 cm correction cluster on the right around frames 35–41 that could affect active signing and deserves visual comparison. Maintaining constant bone length is **not permission** to alter linguistic hand location without checking.

### 9.5 Visual comparison script and encountered error

**`scripts/compare_constrained_motion.py`** — creates side-by-side original vs constrained 3D upper-body animation with fixed camera bounds and frame-specific wrist-shift labels.

An initial run failed with:

```text
IndexError: boolean index did not match indexed array along axis 1;
size of axis is 33 but size of corresponding boolean axis is 3
```

Cause: the stacked array had shape `(236,33,3)`, but the original boolean mask was not one boolean per 3D point. Correct fix:

```python
points = np.concatenate([original, corrected], axis=0)
points = points.reshape(-1, 3)
points = points[np.isfinite(points).all(axis=1)]
```

Another run failed because PowerShell was in `E:\SPL-02` instead of `E:\SPL-02\bdsl-g2motion`; relative `scripts/...` and `data/...` paths were resolved against the wrong directory. Fixed by:

```powershell
cd E:\SPL-02\bdsl-g2motion
python scripts\compare_constrained_motion.py `
    --input "data\processed\constrained_motion\LOVE\video01_constrained.npz"
```

**User-confirmed:** comparison video was created at `data/processed/constrained_viz/LOVE/video01_comparison.mp4`. **Not independently confirmed:** that its motion visually preserves sign fidelity. The default viewer displays only arms/upper body, not complete finger semantics.

---

## 10. VRM avatar choice, structure, and rig inspection

### 10.1 Why VRM

BdSL includes fine finger configurations, making a rig with explicit finger bones essential. A VRM 1.0 humanoid avatar was placed at:

`assets/avatar/avatar.vrm`

The selected model's rig supports individual finger articulation. The project initially explored a VRM character as an alternative to rigs with incomplete fingers.

### 10.2 File-format inspection

**`scripts/inspect_vrm.py`** — reads the glTF/GLB JSON chunk inside `.vrm` using `struct` and `json`, checks `VRMC_vrm` (VRM 1.0) or older `VRM` extension mappings, identifies humanoid bones, finger mappings and skin-joint counts, and exports a report.

```powershell
python scripts\inspect_vrm.py `
    --input "assets\avatar\avatar.vrm"
```

**Verified result:**

```text
Format: VRM 1.0
Nodes: 154
Skins: 3
Skin 0: 126 joints
Skin 1: 126 joints
Skin 2: 126 joints
```

**Verified report:** `data/reports/avatar/vrm_rig_report.json`.

### 10.3 Important humanoid bone nodes

| Human bone | Node ID | glTF node name |
|---|---:|---|
| hips | 1 | J_Bip_C_Hips |
| spine | 2 | J_Bip_C_Spine |
| chest | 3 | J_Bip_C_Chest |
| upperChest | 4 | J_Bip_C_UpperChest |
| neck | 9 | J_Bip_C_Neck |
| head | 10 | J_Bip_C_Head |
| leftShoulder | 52 | J_Bip_L_Shoulder |
| leftUpperArm | 53 | J_Bip_L_UpperArm |
| leftLowerArm | 54 | J_Bip_L_LowerArm |
| leftHand | 55 | J_Bip_L_Hand |
| rightShoulder | 71 | J_Bip_R_Shoulder |
| rightUpperArm | 72 | J_Bip_R_UpperArm |
| rightLowerArm | 73 | J_Bip_R_LowerArm |
| rightHand | 74 | J_Bip_R_Hand |

Each hand has mapped thumb, index, middle, ring and little-finger joints, with **3 mapped bones per digit**, or **15 bones per hand / 30 finger bones total**.

The thumb mappings were metacarpal/proximal/distal; index/middle/ring/little mappings were proximal/intermediate/distal. Model node IDs and names were inspected rather than assumed.

### 10.4 Rest-pose transform inspection

**`scripts/inspect_vrm_rest_pose.py`** — parsed glTF local node `translation`, quaternion `rotation` (`xyzw`), `scale` or `matrix`; assembled `T @ R @ S` local transforms and multiplied up the node-parent hierarchy to calculate world-space rest positions. It also reported parent names, local quaternion values, and limb lengths.

```powershell
python scripts\inspect_vrm_rest_pose.py `
    --input "assets\avatar\avatar.vrm"
```

**Verified report:** `data/reports/avatar/vrm_rest_pose_report.json`.

### 10.5 Key rest positions and lengths

| Bone | World rest position (model units) |
|---|---|
| Left upper arm root | `[0.1338, 1.4044, -0.0299]` |
| Left lower arm root | `[0.3742, 1.4044, -0.0299]` |
| Left hand root | `[0.6384, 1.4044, -0.0299]` |
| Right upper arm root | `[-0.1338, 1.4044, -0.0299]` |
| Right lower arm root | `[-0.3742, 1.4044, -0.0299]` |
| Right hand root | `[-0.6384, 1.4044, -0.0299]` |

Rest-pose upper limbs:

| Segment | Length |
|---|---:|
| Left upper arm | 0.2404 model units |
| Left forearm | 0.2642 model units |
| Right upper arm | 0.2404 model units |
| Right forearm | 0.2642 model units |
| Full straight-arm reach | **0.5046 model units** |

The near-horizontal symmetrical pose is approximately a T-pose. VRM avatar **left** points toward its **+X** rest side and avatar **right** toward **−X** (relative to the reported model-space positions).

### 10.6 Bone hierarchy

```text
UpperChest
├── LeftShoulder
│   └── LeftUpperArm
│       └── LeftLowerArm
│           └── LeftHand
│               └── 15 mapped finger bones
└── RightShoulder
    └── RightUpperArm
        └── RightLowerArm
            └── RightHand
                └── 15 mapped finger bones
```

Why hierarchy matters: a VRM bone's local quaternion is relative to its **parent transform**. Assigning a world rotation directly as a local rotation can twist or displace descendants. Rest transforms and parent rotations must be respected.

---

## 11. Inverse kinematics target investigation

### 11.1 Input geometry and elbow angles

Given shoulder \(S\), elbow \(E\), wrist \(W\), the *interior elbow angle* is the angle between \(S-E\) and \(W-E\):

\[
\theta=\cos^{-1}\left(
\frac{(S-E)\cdot(W-E)}{\|S-E\|\,\|W-E\|}
\right).
\]

At 180° the arm is nearly straight; near 90° it is bent. The source canonical shoulder–wrist reach is \(\|W-S\|\), expressed in **normalized canonical units**. Those numbers cannot be compared directly to VRM model units.

### 11.2 Script and run

**`scripts/inspect_ik_targets.py`** — prints source interior elbow-angle range and shoulder–wrist reach, alongside known avatar limb geometry.

```powershell
python scripts\inspect_ik_targets.py `
    --input "data\processed\canonical_motion\LOVE\video01_canonical_motion.npz"
```

### 11.3 Verified source measurements

| Metric | Left arm | Right arm |
|---|---:|---:|
| Frames analyzed | 118 | 118 |
| Median interior elbow angle | 74.85° | 83.90° |
| Minimum angle | 61.52° | 80.18° |
| Maximum angle | 154.56° | 149.36° |
| Median shoulder–wrist reach | 0.7437 canonical units | 0.9510 canonical units |
| Maximum reach | 1.4391 canonical units | 1.4762 canonical units |

### 11.4 Two-bone reach from the law of cosines

For avatar upper-arm length \(L_1\), forearm length \(L_2\), and interior elbow angle \(\theta\):

\[
 d=\sqrt{L_1^2+L_2^2-2L_1L_2\cos\theta}.
\]

With the inspected avatar lengths:

\[
L_1=0.2404,\quad L_2=0.2642,\quad d_{max}=L_1+L_2=0.5046.
\]

This formula provides a reachable distance for the **avatar's fixed lengths** while preserving the source bend angle, but it does not uniquely determine elbow bend plane or global arm orientation.

---

## 12. Candidate fixed-length arm joint targets

### 12.1 Method

Rather than directly scale canonical shoulder–wrist coordinates, use the source limb **directions**:

\[
\hat u_t=\frac{E_t-S_t}{\|E_t-S_t\|}, \qquad
\hat v_t=\frac{W_t-E_t}{\|W_t-E_t\|}.
\]

With shoulder at local origin and VRM lengths:

\[
S^{*}_t=(0,0,0),
\quad E^{*}_t=L_1\hat u_t,
\quad W^{*}_t=E^{*}_t+L_2\hat v_t.
\]

This **preserves the observed two segment directions** while using fixed avatar segment lengths. It is a position-level prototype, **not a complete IK solver**: there is no collision avoidance, elbow joint limit handling, wrist optimization or local bone quaternion output at this point.

### 12.2 Script and command

**`scripts/build_ik_targets.py`** — designed to calculate `(T,3,3)` shoulder/elbow/wrist arm targets for each side and store masks and avatar lengths.

```powershell
python scripts\build_ik_targets.py `
    --input "data\processed\canonical_motion\LOVE\video01_canonical_motion.npz"
```

Planned output: `data/processed/ik_targets/LOVE/video01_ik_targets.npz`.

**Execution status:** script and command supplied, but no successful run output was shown in the conversation.

### 12.3 Source-to-avatar coordinate mismatch

The source canonical X-axis was built from **left shoulder to right shoulder**, while VRM +X corresponds to the rig's left-arm side. Therefore simply copying those directional vectors can reverse left/right or forward/backward movement; this requires calibration.

---

## 13. Candidate source-to-VRM coordinate calibration

### 13.1 Proposed mapping

A trial **180° rotation about Y**:

\[
R_y(\pi)=\begin{bmatrix}
-1&0&0\\
0&1&0\\
0&0&-1
\end{bmatrix}, \quad
(x,y,z)\mapsto(-x,y,-z).
\]

It has \(\det R=+1\), meaning it is a proper 3D rotation (not a reflection). With row-vector NumPy data, coordinates were transformed using `arm_targets @ R.T`.

For each shoulder-relative candidate arm:

\[
P^{avatar}_j=R_y(\pi)P^{source}_j+S^{VRM}_{rest}.
\]

The left and right shoulder roots are set to the inspected avatar upper-arm root positions.

### 13.2 Script and command

**`scripts/calibrate_ik_targets.py`** — candidate transformation, length checks and framewise `left_arm_world/right_arm_world` plus validity masks. Metadata explicitly declares `coordinate_mapping_status="candidate_unverified"`.

```powershell
python scripts\calibrate_ik_targets.py `
    --input "data\processed\ik_targets\LOVE\video01_ik_targets.npz"
```

Planned output: `data/processed/calibrated_ik/LOVE/video01_calibrated_ik.npz`.

**Execution status:** command supplied; no console confirmation of generated output was shown.

### 13.3 Candidate visualization

**`scripts/visualize_ik_targets.py`** — renders static gray VRM rest arms alongside left/right moving arm target sticks, with fixed camera framing.

```powershell
python scripts\visualize_ik_targets.py `
    --input "data\processed\calibrated_ik\LOVE\video01_calibrated_ik.npz"
```

Planned output: `data/processed/ik_viz/LOVE/video01_ik_preview.mp4`.

**Status:** visualization was designed, but the result was **not shown or reviewed**. The 180° mapping remains a candidate and must not be called a confirmed calibration.

---

## 14. From joint directions to VRM local quaternions

### 14.1 Motivation

glTF and VRM skeleton joints are animated by **local rotations** relative to parent transforms. The target arm's shoulder–elbow and elbow–wrist directions specify a bone's longitudinal direction, but **not its full twist around that direction**. A minimum-rotation baseline is therefore used, with the understanding that elbow twist and anatomical constraints remain unsolved.

### 14.2 Rotation-between-vectors math

For normalized source and target bone directions \(a,b\):

\[
\mathbf c=a\times b,
\qquad
\cos\theta=a\cdot b,
\qquad
\theta=\operatorname{atan2}(\|\mathbf c\|,a\cdot b).
\]

If \(\|\mathbf c\|>0\), choose axis \(\hat n=\mathbf c/\|\mathbf c\|\), then construct an axis-angle rotation \(R=\operatorname{Rot}(\hat n,\theta)\). Parallel and anti-parallel directions need special cases; an anti-parallel direction can use any perpendicular 180° axis.

### 14.3 Rest-to-target and local rotation

Let \(R_{upper,rest}^{world}\) be the avatar upper arm's rest world orientation, \(R_{parent,rest}^{world}\) its parent's world rotation, and \(\Delta R_{upper}\) the rotation matching the rest bone axis to the target axis.

\[
R_{upper,target}^{world}=
\Delta R_{upper} R_{upper,rest}^{world},
\]

\[
R_{upper,target}^{local}=
(R_{parent,rest}^{world})^T R_{upper,target}^{world}.
\]

For forearm, first account for the newly rotated upper arm and the lower arm's rest local rotation. Apply the additional minimum rotation needed to align the forearm with its target direction; then recover the **lower-arm local rotation** relative to the animated upper-arm world rotation.

The prototype uses `scipy.spatial.transform.Rotation` and stores quaternion order **`xyzw`**. A quaternion and its negation represent the same physical rotation; consistent signs across consecutive frames reduce interpolation discontinuity:

\[
\text{if }q_t\cdot q_{t-1}<0,\quad q_t\leftarrow -q_t.
\]

### 14.4 Forward-kinematics (FK) verification

After generating candidate rotations, reconstruct target elbow and wrist from the avatar's rest limb vectors and fixed lengths. Define:

\[
\varepsilon_E=\|E_{FK}-E_{target}\|,
\quad
\varepsilon_W=\|W_{FK}-W_{target}\|.
\]

Low errors indicate **internal consistency** of the constructed bone directions and lengths, *not* anatomical validity, signed language correctness, correct coordinate calibration, or visual success. Additional independent FK comparison against actual VRM nodes is still needed.

### 14.5 Script and command

**`scripts/build_vrm_arm_rotations.py`** — designed to read the avatar glTF node transforms, compute candidate local upper-/lower-arm rotations for both sides, normalize/sign-unwind quaternion tracks, print FK errors, and save four `(T,4)` raw local quaternion tracks.

Requires `scipy`:

```powershell
python -m pip install scipy
```

Run:

```powershell
python scripts\build_vrm_arm_rotations.py `
    --avatar "assets\avatar\avatar.vrm" `
    --targets "data\processed\calibrated_ik\LOVE\video01_calibrated_ik.npz"
```

Planned output: `data/processed/vrm_rotations/LOVE/video01_arm_rotations.npz`.

Expected keys:

```text
left_upper_arm_local_quat     (118, 4)
left_lower_arm_local_quat     (118, 4)
right_upper_arm_local_quat    (118, 4)
right_lower_arm_local_quat    (118, 4)
timestamps_ms
quaternion_order = xyzw
status = candidate_requires_visual_validation
```

**Status:** script code was supplied, but successful quaternion generation and reported numerical FK error values were **not provided**.

### 14.6 Essential limitation of this prototype

The procedure is a **minimum rotation alignment baseline**, not a full IK/retargeting solution. It does not yet solve anatomical roll/twist, elbow limits, torso/shoulder girdle rotation, finger pose, wrist orientation, coarticulation, or self-collision. The target calibration also remains unverified. Treat all resulting quaternions as experimental.

---

## 15. Browser playback prototype: Three.js and VRM

### 15.1 Why a browser prototype

A stick-figure animation validates numerical point trajectories only. A real VRM viewer tests whether applying rotations to the **actual skinned humanoid hierarchy** deforms and moves the mesh plausibly. This is required before adding fingers or training a generator to output rigged motion.

### 15.2 Export quaternion tracks for JavaScript

**`scripts/export_vrm_rotations.py`** — converts the NPZ rotation tracks into JSON with `times` in seconds, one quaternion array per humanoid bone, and `null` where frames are invalid. JSON format identifier `vrm_raw_local_quaternions_v1`; status `experimental_unverified`.

```powershell
python scripts\export_vrm_rotations.py `
    --input "data\processed\vrm_rotations\LOVE\video01_arm_rotations.npz" `
    --output "frontend\vrm-prototype\public\motion.json"
```

**Status:** command supplied; export success was not independently shown.

### 15.3 Vite project and dependencies

A separate frontend proof of concept was created under `frontend/vrm-prototype/`:

```powershell
cd frontend
npm create vite@latest vrm-prototype -- --template vanilla
cd vrm-prototype
npm install
npm install three @pixiv/three-vrm
Copy-Item "..\..\assets\avatar\avatar.vrm" ".\public\avatar.vrm"
```

The prototype should have:

```text
frontend/vrm-prototype/
├── index.html
├── package.json
├── public/
│   ├── avatar.vrm
│   └── motion.json
└── src/
    └── main.js
```

The success of Vite starting was directly observed; existence/validity of every public asset was not separately verified from browser output.

### 15.4 Viewer implementation

**`frontend/vrm-prototype/src/main.js`** — provided as a minimal Three.js VRM player:

- Creates scene, camera, hemispherical/directional lights, grid, orbit controls and WebGL renderer.
- Loads `avatar.vrm` via `GLTFLoader` and `VRMLoaderPlugin`.
- Loads `motion.json` via `fetch`.
- Accesses `leftUpperArm`, `leftLowerArm`, `rightUpperArm`, `rightLowerArm` via `vrm.humanoid.getRawBoneNode(...)`.
- Uses `VRMLoaderPlugin(..., { autoUpdateHumanBones: false })` so normalized humanoid updates do not overwrite directly applied raw-bone poses.
- Stores rest local bone quaternions.
- Provides Play, Pause, Rest pose and frame-scrub controls.
- Interpolates two adjacent valid quaternion keyframes using spherical linear interpolation (`slerp`).
- Calls `vrm.update(delta)` and renders continuously.
- Leaves all fingers in their default/rest pose.

Quaternion interpolation uses:

\[
q(t)=\operatorname{slerp}(q_i,q_{i+1},\alpha),
\qquad
\alpha=\frac{t-t_i}{t_{i+1}-t_i}.
\]

This is **time interpolation in the player**, not model training.

### 15.5 Run and server status

Command:

```powershell
cd E:\SPL-02\bdsl-g2motion\frontend\vrm-prototype
npm run dev
```

Observed:

```text
Failed to load Vite DevTools integration:
Cannot find package '@vitejs/devtools' ...

VITE v8.3.8 ready in 456 ms
Local: http://localhost:5173/
```

**Interpretation:** The **development server started** despite a DevTools integration warning. The warning by itself does not mean the VRM failed to load. The browser page, avatar mesh appearance, actual bone playback, and correct signing were **not yet reported/verified**.

An optional configuration adjustment discussed was disabling Vite DevTools integration in `vite.config.js`; this was not essential to running the app and was not shown as applied.

---

## 16. Scripts and files inventory (with activities and status)

### 16.1 Python source files

| File | Activity and why it exists | Evidence/status |
|---|---|---|
| `scripts/build_wrist_anchored_hands.py` | Wrist-anchor Hand world points to Pose wrist; measure attachment residuals | **Verified run**, error results captured |
| `scripts/diagnose_hand_alignment.py` | Kabsch rigid fit and similarity scaling to isolate axis/scale mismatch | **Verified run**, fit/scale statistics captured |
| `scripts/build_canonical_hands.py` | Wrist-center hands, construct palm axes, normalize shape, record orientation/scale/mask | **Verified run** |
| `scripts/build_canonical_motion.py` | Torso-centered normalized body plus separate palm-local hands in one NPZ | **Verified run** |
| `scripts/render_canonical_motion.py` | Three-panel animated canonical body and hands; visual QC | First run failed due to FFmpeg; successful render not separately evidenced |
| `scripts/validate_canonical_motion.py` | Bone length variability, body joint jumps, palm orthogonality and angular jumps | **Verified run**, full results captured |
| `scripts/constrain_bone_lengths.py` | Fixed-median forearm length candidate; preserves original representation | **Verified output**; length correction checked |
| `scripts/compare_constrained_motion.py` | Compare original/constrained skeleton side-by-side with wrist offsets | First array-shape error fixed; **MP4 creation confirmed** |
| `scripts/inspect_vrm.py` | Parse VRM metadata, mapped humanoid/finger bones and skin joint counts | **Verified run** |
| `scripts/inspect_vrm_rest_pose.py` | Parse local transforms, compose FK hierarchy, find rest positions and limb lengths | **Verified run** |
| `scripts/inspect_ik_targets.py` | Measure source elbow angles/reach and avatar reach | **Verified run** |
| `scripts/build_ik_targets.py` | Fixed-avatar-length shoulder–elbow–wrist position targets | **Designed; run result not shown** |
| `scripts/calibrate_ik_targets.py` | Trial 180° Y rotation and placement at avatar shoulders | **Designed; mapping unverified** |
| `scripts/visualize_ik_targets.py` | Animate gray rest arms and moving calibrated targets | **Designed; visualization not confirmed** |
| `scripts/build_vrm_arm_rotations.py` | Generate candidate parent-local upper/lower arm quaternions, FK errors | **Designed; run results not shown** |
| `scripts/export_vrm_rotations.py` | NPZ-to-JSON export for browser playback | **Designed; export success not shown** |

### 16.2 Numerical, report, and media outputs

| Path | Purpose | Evidence/status |
|---|---|---|
| `data/processed/aligned_hands/LOVE/video01_wrist_aligned.npz` | Translation-only candidate hands and residuals | **Verified saved** |
| `data/processed/alignment_diagnostics/LOVE/video01_alignment_test.npz` | Rigid/similarity candidates and scales | **Verified saved** |
| `data/processed/canonical_hands/LOVE/video01_canonical_hands.npz` | Canonical hand shape and palm orientation | **Verified saved** |
| `data/processed/canonical_motion/LOVE/video01_canonical_motion.npz` | Combined body + palm-local motion | **Verified saved** |
| `data/processed/canonical_viz/LOVE/video01_canonical_motion.mp4` | Three-panel canonical visualization | Output targeted; first failed, later success not explicitly shown |
| `data/processed/constrained_motion/LOVE/video01_constrained.npz` | Constrained candidate and original body | **Verified saved via subsequent inspection** |
| `data/processed/constrained_viz/LOVE/video01_comparison.mp4` | Original/constrained 3D side-by-side | **User confirmed creation** |
| `data/reports/avatar/vrm_rig_report.json` | VRM bone map, skin/nodes | **Verified saved** |
| `data/reports/avatar/vrm_rest_pose_report.json` | Rest joint positions and bone-length report | **Verified saved** |
| `data/processed/ik_targets/LOVE/video01_ik_targets.npz` | Fixed-length source-oriented arm targets | Planned; not confirmed |
| `data/processed/calibrated_ik/LOVE/video01_calibrated_ik.npz` | Candidate VRM-world arm points | Planned; not confirmed |
| `data/processed/ik_viz/LOVE/video01_ik_preview.mp4` | Calibration preview | Planned; not confirmed |
| `data/processed/vrm_rotations/LOVE/video01_arm_rotations.npz` | Four local quaternion tracks | Planned; not confirmed |
| `frontend/vrm-prototype/public/avatar.vrm` | Copied VRM asset for browser | Command supplied; actual browser load not confirmed |
| `frontend/vrm-prototype/public/motion.json` | Browser-readable arm tracks | Planned export; not confirmed |
| `frontend/vrm-prototype/src/main.js` | Viewer implementation | Code supplied; Vite server confirmed, browser result pending |

**Original avatar:** `assets/avatar/avatar.vrm` — **verified existing**, VRM 1.0.  
**Phase 1 provenance:** cleaned, QC-reviewed landmarks remain in their existing directories; Phase 2 transformations should not overwrite those originals.

---

## 17. Chronological commands, with meaning

The following commands were provided and/or executed during Phase 2. Paths below are relative to repository root unless explicitly changed. A **trailing PowerShell backtick** continues the command on the next line; it is not a Python operator.

| Command / action | Purpose | Observed outcome |
|---|---|---|
| `python scripts\build_wrist_anchored_hands.py --input "data\cleaned_motion\LOVE\video01_cleaned.npz"` | Initial hand-body attachment test | 7–8 cm residuals; saved NPZ |
| `python scripts\diagnose_hand_alignment.py --input "data\cleaned_motion\LOVE\video01_cleaned.npz"` | Compare translation, rigid and similarity fitting | Error/scale summary recorded |
| `python scripts\build_canonical_hands.py --input "data\cleaned_motion\LOVE\video01_cleaned.npz"` | Create palm-local hands | 118 valid/hand |
| `python scripts\build_canonical_motion.py --cleaned "data\cleaned_motion\LOVE\video01_cleaned.npz" --hands "data\processed\canonical_hands\LOVE\video01_canonical_hands.npz"` | Combine canonical body and hands | 31.86 cm scale; all 118 frames valid |
| `python scripts\render_canonical_motion.py --input "data\processed\canonical_motion\LOVE\video01_canonical_motion.npz"` | Visualize motion | Initial FFmpeg executable not found |
| `ffmpeg -version`, `winget install --id Gyan.FFmpeg -e`, `where.exe ffmpeg` | Check/install/find FFmpeg executable | Remediation instructions provided |
| `python -c "import matplotlib.animation as a; print(a.writers.is_available('ffmpeg'))"` | Check Matplotlib writer availability | Verification command supplied |
| `python scripts\validate_canonical_motion.py --input "data\processed\canonical_motion\LOVE\video01_canonical_motion.npz"` | Measure stability | Forearm variability and palm angles recorded |
| `python scripts\constrain_bone_lengths.py --input "data\processed\canonical_motion\LOVE\video01_canonical_motion.npz"` | Fixed-forearm baseline | Derived NPZ verified |
| Interactive `python`; `np.load(...); np.linalg.norm(...)` | Check CV and wrist displacement | ~0% corrected length CV, max wrist shift 8.44/5.70 cm |
| `python scripts\compare_constrained_motion.py --input "data\processed\constrained_motion\LOVE\video01_constrained.npz"` | Render original vs constrained | First shape error, then MP4 created |
| `cd E:\SPL-02\bdsl-g2motion` | Fix wrong working directory for relative paths | Command rerun successfully |
| `python scripts\inspect_vrm.py --input "assets\avatar\avatar.vrm"` | Inspect VRM metadata and finger bone mapping | VRM 1.0, 154 nodes, 3 skins, 30 finger bones |
| `python scripts\inspect_vrm_rest_pose.py --input "assets\avatar\avatar.vrm"` | Inspect transforms and physical rest lengths | 0.2404/0.2642 per arm |
| `python scripts\inspect_ik_targets.py --input "data\processed\canonical_motion\LOVE\video01_canonical_motion.npz"` | Source angle and reach analysis | Elbow angle/reach statistics recorded |
| `python scripts\build_ik_targets.py --input "data\processed\canonical_motion\LOVE\video01_canonical_motion.npz"` | Generate avatar-length arm targets | Run not confirmed |
| `python scripts\calibrate_ik_targets.py --input "data\processed\ik_targets\LOVE\video01_ik_targets.npz"` | Trial axis mapping | Run not confirmed |
| `python scripts\visualize_ik_targets.py --input "data\processed\calibrated_ik\LOVE\video01_calibrated_ik.npz"` | Visual axis sanity check | Run not confirmed |
| `python -m pip install scipy` | Provide rotation math for quaternion script | Suggested if missing |
| `python scripts\build_vrm_arm_rotations.py --avatar "assets\avatar\avatar.vrm" --targets "data\processed\calibrated_ik\LOVE\video01_calibrated_ik.npz"` | Generate raw-bone rotations | Run not confirmed |
| `python scripts\export_vrm_rotations.py --input "data\processed\vrm_rotations\LOVE\video01_arm_rotations.npz" --output "frontend\vrm-prototype\public\motion.json"` | Prepare browser JSON | Run not confirmed |
| `npm create vite@latest vrm-prototype -- --template vanilla`, `npm install`, `npm install three @pixiv/three-vrm` | Initialize browser player | Vite project/dev server subsequently confirmed |
| `Copy-Item "..\..\assets\avatar\avatar.vrm" ".\public\avatar.vrm"` | Copy VRM into browser static assets | Command supplied, copy not separately confirmed |
| `npm run dev` | Start viewer at localhost | **Vite 8.3.8 ready**, DevTools warning non-fatal |

### Example: inspect corrected forearm stability and wrist shift

```python
import numpy as np

d = np.load("data/processed/constrained_motion/LOVE/video01_constrained.npz")
original = d["pose_body_canonical"]
corrected = d["pose_body_constrained"]
shoulder_width_cm = float(d["body_scale_m"]) * 100

for name, elbow, wrist in [("Left", 13, 15), ("Right", 14, 16)]:
    length = np.linalg.norm(corrected[:, elbow] - corrected[:, wrist], axis=1)
    cv = np.std(length) / np.mean(length) * 100
    offset = np.linalg.norm(corrected[:, wrist] - original[:, wrist], axis=1)
    print(name, "length variation %:", cv)
    print(name, "mean wrist shift cm:", np.mean(offset) * shoulder_width_cm)
    print(name, "maximum wrist shift cm:", np.max(offset) * shoulder_width_cm)
```

This calculation was used to show that enforcing bone lengths can move wrists away from linguistically important targets.

---

## 18. Engineering trade-offs and decisions

### 18.1 Why not combine hand and body world XYZ directly?

Different coordinate origins and independent estimators; naive concatenation does not guarantee correct absolute hand position, orientation or scale.

### 18.2 Why reject per-frame similarity scaling?

Similarity fit used scales around 0.33–0.37 median and varied widely. Applying those to avatar bone sizes frame-by-frame could make hands visibly shrink/grow. Retarget finger **shape and orientation**, not inferred raw hand size.

### 18.3 Why normalize by fixed median shoulder width?

Removes major subject-scale differences without varying torso scale frame-by-frame. Still does not guarantee physically accurate source skeletal proportions.

### 18.4 Why keep palm features separate?

Wrist location, palm orientation, and finger articulation require different mapping strategies and have different error sources. A single unverified 3D transformation would conflate them.

### 18.5 Why constrain forearms, then inspect wrist shifts?

Fixed anatomy is necessary for rigs but cannot override sign location. The candidate reduced length variation to floating-point noise at the cost of shifting wrists up to 8.44 cm/5.70 cm, highlighting the need for constrained IK that balances bone lengths and wrist targets.

### 18.6 Why use a real VRM model rather than only stick-figure plotting?

The real skinning hierarchy and rest rotations reveal deformations, joint twist, wrong axes and mirroring invisible in point-only plots.

### 18.7 Why start with arms before fingers?

Arm position determines the signing location. Finger posture can be added only after upper-arm/forearm/wrist orientation and coordinate calibration are credible. This is staged engineering, not a trained hierarchy of neural models.

---

## 19. Training-related techniques and their actual status

The user-facing project goal includes a gloss-conditioned **generative motion** model. However, **no neural network was trained, fine-tuned, or evaluated in Phase 2**. No optimizer, epoch schedule, training/validation split, diffusion noise process, learned loss function, or trained weight checkpoint was reported. The following are **preprocessing/model-design strategies**, not completed training tricks:

| Technique | Current use | Future relevance |
|---|---|---|
| Fixed median shoulder normalization | Implemented in canonical body | Less source size variation for learning |
| Wrist/palm-local hand features | Implemented | Separates articulation from hand size/camera origin |
| Short-gap imputation with provenance masks | Carried over from Phase 1 | Distinguishes observed from estimated frames during training/loss masking |
| Separate body and hand validity masks | Implemented | Avoid invalid frames contaminating a loss |
| Temporal frame timestamps | Retained | Duration modeling, resampling and animation sync |
| Framewise palm orientation features | Implemented but global frame unverified | Candidate hand-orientation modeling |
| Fixed avatar bone lengths | Experimental kinematic baseline | Constrained retargeting/physical validity |
| Quaternion sign continuity | Designed in rotation generator | Prevents spurious interpolation discontinuities |
| Spherical interpolation (SLERP) | Designed in browser playback | Smooth sampling between rotation keyframes |
| Rest/bone-name mapping | VRM rig verified | Domain adaptation to actual avatar hierarchy |

**Future, not completed:** a small gloss-conditioned diffusion model; retrieval baseline; deterministic recurrent/Transformer baseline; signer-independent data splits; denoising and bone-length/handshape/velocity losses; phase-aware duration modeling; transition learning; BdSL reviewer scoring. These must not be presented in the defense as trained or proven without separate experiment records.

---

## 20. Current limitations and technical risks

1. **Coordinate calibration unverified:** the proposed 180° Y-axis transform must be compared with the actual source video and confirmed not to mirror the sign.
2. **Pose-to-hand orientation unresolved:** canonical hand basis is hand-local; it has not been calibrated to torso-space/VRM-world orientation.
3. **Elbow roll/twist underdetermined:** bone direction alone cannot define a full 3D rotation, requiring bend-plane and joint-limit constraints.
4. **VRM quaternions still candidate:** local quaternion math must be independently checked against Three.js actual skinned bone transforms and rest rotations.
5. **Arm target placement simplified:** shoulder roots are fixed to avatar rest positions; shoulder girdle/trunk motion is not yet retargeted.
6. **No finger rotations on avatar:** finger joints are mapped but not yet driven by the hand data.
7. **Handshape and linguistics not yet validated:** a geometric trajectory is not necessarily a correct BdSL sign.
8. **Potentially changing source hand scale:** canonical features are normalized per frame; stability/continuity should be tested across dataset.
9. **Only `LOVE/video01` explored deeply in Phase 2:** outputs and observations cannot be assumed representative of all 20 LOVE recordings or all ~50 glosses.
10. **Visual outputs not all confirmed:** creation of the constrained comparison MP4 and Vite server start were confirmed; accurate browser avatar playback was not.
11. **No generative training or metrics:** synthesis quality, unseen signer generalization and sentence transitions have not been measured.
12. **Avatar adaptation:** VRM bone names and rest transforms are model-specific; hardcoded positions/lengths are experimental and should later be read from the VRM report automatically.

---

## 21. Recommended Phase 2 acceptance gate

Before declaring Phase 2 ready for motion-model training, require:

- [x] Valid canonical pose/hands for one test clip (`LOVE/video01`: 118/118).
- [x] Kinematic diagnostics and documented forearm variability.
- [x] Non-destructive constrained-motion candidate and wrist-shift measurement.
- [x] A VRM avatar with complete arm/finger bone mapping.
- [x] A verified VRM rest-pose/limb-length report.
- [ ] Candidate source-to-avatar coordinate system verified against source overlay.
- [ ] Numeric quaternion generation tested, with full FK reconstruction errors recorded.
- [ ] Actual VRM avatar visibly moves correctly, no arm mirroring or severe twist.
- [ ] Signing-hand location visually compared with reference video.
- [ ] Wrist/palm world-orientation mapping validated.
- [ ] Detailed finger pose mapped to rig and validated.
- [ ] BdSL signer/reviewer checks linguistic handshape, location, orientation, movement.
- [ ] Repeat across multiple recordings/signers/glosses rather than one sample.

These unchecked items are **work remaining**, not Phase 2 achievements.

---

## 22. Next implementation steps

1. In browser, confirm `http://localhost:5173/` shows actual VRM mesh, motion controls and no asset-loading errors.
2. Confirm `frontend/vrm-prototype/public/motion.json` contains 118 frames and four nonempty quaternion tracks; inspect browser console for errors.
3. Validate quaternion generation/FK error numbers against actual VRM bone transforms rather than only internal direction formulas.
4. Play `LOVE/video01` side by side with original sign overlay; confirm left/right and forward/backward motion.
5. Improve calibration and elbow bend-plane/twist constraint if arms appear mirrored or rotated incorrectly.
6. Calibrate hand palm orientation to avatar hand wrist; map canonical 21 hand landmarks to finger joint angles/rotations.
7. Run sign reviewer visual check for handshape, palm orientation, location, movement and timing.
8. Batch canonical processing and motion-to-rig validation after the single-clip pipeline is robust.
9. Only then create training-ready, versioned gloss-to-motion examples and benchmark retrieval/deterministic baselines before generative model training.

---

## 23. Short defense script

> In Phase 2, we worked on converting MediaPipe body and hand landmarks into a representation suitable for 3D avatar animation. We first demonstrated that simply placing hand-world coordinates on the body wrist produces approximately 7–8 cm mismatch with coarse pose hand points. Rigid and similarity diagnostics reduced residual error, but similarity fitting required unstable scale factors around one-third, so we did not adopt it as a final solution. Instead we built wrist-centered, palm-local hand features and torso-centered body features normalized by the median shoulder width, which was 31.86 cm in the LOVE sample. All 118 frames had valid canonical representations. We then checked anatomical consistency and discovered that the estimated left forearm length varied by 10.88%, versus 5.33% on the right. A fixed-length constraint reduced that variation almost to zero, but moved the wrists by up to 8.44 cm and 5.70 cm; this showed why preserving signing location is as important as geometric consistency. Next we inspected a VRM 1.0 avatar with 154 nodes and 30 mapped finger bones, measured its rest upper-arm and forearm lengths as 0.2404 and 0.2642 model units, and prepared candidate fixed-length arm targets and parent-local quaternion animation. A Vite/Three.js VRM viewer has been started, but coordinate calibration and actual visual fidelity must still be verified. We have **not yet trained a generative ML model**; this phase develops and validates the prerequisite motion representation and retargeting pipeline.

---

## 24. Appendix: glossary and formulas

| Term | Meaning |
|---|---|
| **World landmark coordinates** | 3D coordinates produced by a landmark estimator, in its defined reference frame |
| **Torso-local** | Coordinates relative to torso center and orientation |
| **Palm-local** | Hand points relative to palm/wrist coordinate basis |
| **Kabsch algorithm** | Least-squares proper rigid rotation aligning corresponding 3D points |
| **Similarity transform** | Rotation, translation, and uniform scale |
| **SVD** | Singular value decomposition, used to find stable optimal rotations |
| **CV / relative length variability** | Ratio of length standard deviation to central length, used to detect bone-size inconsistency |
| **FK** | Forward kinematics: compute joint positions given bone rotations, hierarchy and lengths |
| **IK** | Inverse kinematics: determine joint configuration from end-effector constraints |
| **Quaternion** | 4-component representation of a 3D rotation, commonly `xyzw` in SciPy/Three.js data |
| **SLERP** | Spherical interpolation between two rotations |
| **Rest pose** | Avatar's baseline joint pose before animation |
| **Raw bone node** | Bone node using the original glTF rig hierarchy/rest transforms |
| **Normalized VRM humanoid** | VRM library abstraction normalizing humanoid bone conventions, distinct from raw nodes |
| **Coarticulation** | Interaction between signs such that transitions influence their realized movements |

### Formula reference

1. Wrist-centered hand: \(H_j-H_0\).
2. Translation attachment: \(P_w+(H_j-H_0)\).
3. Rigid transform: \(RX+t\).
4. Similarity transform: \(sRX+t\).
5. Palm-relative feature: \((H_j-H_0)B/\ell_{palm}\).
6. Torso-relative feature: \((P_j-S_c)B_{torso}/s_{body}\).
7. Measured bone length: \(L_t=\|P_{b,t}-P_{a,t}\|\).
8. Fixed-length wrist: \(W'=E+L\frac{W-E}{\|W-E\|}\).
9. Physical wrist shift: \(100s_{body}\|W'-W\|\) cm.
10. Elbow angle: \(\arccos\frac{(S-E)\cdot(W-E)}{\|S-E\|\|W-E\|}\).
11. Two-bone reach: \(d=\sqrt{L_1^2+L_2^2-2L_1L_2\cos\theta}\).
12. Joint direction retarget: \(E^*=S^*+L_1\hat u\), \(W^*=E^*+L_2\hat v\).
13. Candidate 180° Y rotation: \(R_y(\pi)=\operatorname{diag}(-1,1,-1)\).
14. Parent-local rotation: \(R_{child}^{local}=(R_{parent}^{world})^{-1}R_{child}^{world}\).
15. Quaternion sign continuity: \(q_t\leftarrow-q_t\) if \(q_t\cdot q_{t-1}<0\).
16. SLERP for playback: \(q(t)=\operatorname{slerp}(q_i,q_{i+1},\alpha)\).

---

**Final status:** Phase 2's **canonical motion, anatomical diagnostics and avatar rig inspection** were verified on `LOVE/video01`. The later **VRM joint rotation and playback path is a candidate prototype**, with the Vite development server successfully running but avatar animation correctness still to be established. No generative neural model was trained in this phase.
