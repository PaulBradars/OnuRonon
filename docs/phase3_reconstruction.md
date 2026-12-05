# Phase 3: dataset landmark reconstruction

Run from the repository root with Python and NumPy installed:

```powershell
python scripts/reconstruct_motion.py --input-root data/landmarks --output-root data/reconstructed --report-root data/quality_reports/reconstruction_v1 --gloss LOVE --window 5 --max-gap 2
```

Omit `--gloss LOVE` to process every gloss with `*_landmarks.npz` files. The input files remain unchanged. Each output at `data/reconstructed/<GLOSS>/<VIDEO>_landmarks_reconstructed.npz` contains every original array, plus for each of the six landmark channels:

- `<channel>_reconstructed`: XYZ with short internal gaps filled and conservative local smoothing; other coordinates preserved.
- `<channel>_filled_mask`: frame and joint positions interpolated across an observed gap.
- `<channel>_usable_mask`: finite XYZ positions after reconstruction.

`pose_world_arm_constrained_candidate` contains an experimental fixed-length arm fit. It preserves a reachable wrist and adjusts an unreachable wrist to the nearest feasible reach. It is kept separate from `pose_world_reconstructed` and is **not** a validated training target or VRM animation target. Hand-world channels are smoothed independently and remain hand centered, not registered to pose world.

The run writes `results.csv` and `results.json` under `data/quality_reports/reconstruction_v1/`. They include observation and usability rates, filled-point counts, smoothing adjustments, bone-length variability, candidate elbow and wrist displacements, and per-file errors. Review large wrist displacements against source video before considering the candidate for downstream use. The script returns a nonzero exit code if any video fails.

This stage does not use MediaPipe confidence as a weight, calibrate coordinate systems, retarget to an avatar, or train a model. Original timestamps remain unchanged.

## Review a recording

Render a four-panel audit video from one reconstructed file:

```powershell
python scripts/render_reconstruction_audit.py --input data/reconstructed/LOVE/video17_landmarks_reconstructed.npz
```

Open `data/quality_reports/reconstruction_v1/audit/LOVE/video17_audit.mp4`. The panels show the source video, original pose-world skeleton, reconstructed pose-world skeleton, and fixed-length candidate. Both skeleton colors and their 2D world-axis projection are for comparison within this audit; they are not a camera calibration or an overlay aligned to the source video. The bottom-right panel displays the candidate's wrist shift from the reconstructed pose at each frame. Pause where the hand approaches the face or where the reported shift rises, and check whether the candidate preserves the apparent sign. The output path can be changed with `--output`; a different source MP4 can be supplied with `--video`.
