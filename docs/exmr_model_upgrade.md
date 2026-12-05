# ExMR model upgrade candidate

The existing v4/v5 motion is derived from MediaPipe landmarks and local fitting. ExMR is a separate video-to-SMPL-X model candidate that estimates body and finger motion jointly. Its output must be checked against the source video before it replaces any dataset files.

## Local prerequisites

The official source is cloned into `experiments/exmr_upstream/` (ignored by Git). Its tested setup is Ubuntu/Linux, Python 3.12, CUDA 12.8 and a GPU with about 8 GB of VRAM. This computer has Ubuntu under WSL and an RTX 3060 with 12 GB, but its current Ubuntu Python is 3.14. Use a separate Python 3.12 environment for ExMR; do not install its requirements into the existing Windows `.venv`.

ExMR needs three registered or gated assets that are absent from this workspace:

1. SMPL-X v1.1 `models_smplx_v1_1.zip` from https://smpl-x.is.tue.mpg.de/
2. MANO `mano_v1_2.zip` from https://mano.is.tue.mpg.de/
3. Approved access to `facebook/sam-3d-body-dinov3` at https://huggingface.co/facebook/sam-3d-body-dinov3

After installing Python 3.12 in Ubuntu, follow the official [ExMR installation instructions](https://github.com/twehrbein/ExMR/blob/main/docs/INSTALL.md) in `experiments/exmr_upstream/`, then download its checkpoints with its `tools/download_models.py`. The model download script verifies the files and reports their individual licenses. Do not send the BdSL source videos to an online demo.

## First evaluation clip

Run the official model on a clip with visible palm and handshape errors. For a fixed camera, use `-s`:

```bash
cd /mnt/e/SPL-02/bdsl-g2motion/experiments/exmr_upstream
python tools/demo.py --video /mnt/e/SPL-02/bdsl-g2motion/dataset/raw/LOVE/video04.mp4 \
  --mode accurate -s --no_render \
  --output_dir /mnt/e/SPL-02/bdsl-g2motion/experiments/exmr_runs/LOVE_video04
```

Then, in PowerShell from the repository root, retarget the ExMR 3D joints to the VRM avatar:

```powershell
.\.venv\Scripts\python.exe -m scripts.import_exmr_preview `
  --results experiments\exmr_runs\LOVE_video04\results.npz `
  --video dataset\raw\LOVE\video04.mp4
```

The frontend shows an **ExMR model** comparison button for recordings with an imported preview. Open `http://127.0.0.1:5174/?preview=LOVE/video04&hands=6`. The importer uses one fixed camera-to-avatar convention and shoulder-width scale; inspect side view, wrist path, palm direction and finger joints. It creates a review candidate, not a replacement for v4/v5. Only expand to all 1,020 recordings after multiple signs pass visual and landmark-overlay review.

## Imported LOVE example

The downloaded `exmr_test_results/results.npz` has 152 frames at 30.03 fps. Joint projection against the existing source landmarks identifies its source as `dataset/raw/LOVE/video02.mp4`. It has been imported into `frontend/public/previews_exmr_v6/LOVE/video02/` with all 152 hand frames present on both sides.

Open `http://127.0.0.1:5174/?preview=LOVE/video02&hands=6` for the avatar comparison. The same preview directory contains `source_vs_exmr.mp4`, a source versus projected-joints video, and `contact_sheet.png`. Recreate them with `scripts/render_exmr_overlay.py`. The overlay checks image alignment; the avatar view is needed to judge depth, palm facing and sign quality.

The separately downloaded `video_results.npz`, `video_amass.npz`, and `video.bvh` in `C:/Users/prott/Downloads/` are another run of LOVE/video02. The AMASS hand and body poses exactly match `video_results.npz`; the BVH has the same 152 frames. Their imported avatar preview is `http://127.0.0.1:5174/?preview=LOVE/video02&hands=7`, with its own `source_vs_exmr.mp4` and `contact_sheet.png` under `frontend/public/previews_exmr_download_v7/LOVE/video02/`. Use the viewer's **Downloaded ExMR** and **Earlier ExMR** buttons to compare runs. The downloaded run differs only slightly from the earlier one, so inspect palm facing and sign readability rather than expecting a major pose change.

## Direct BVH to VRM animation, without source video

The downloaded BVH contains the complete body and finger skeleton. The avatar-only importer maps 52 BVH joints to the VRM's body, legs, arms, wrists and fingers, and applies pelvis translation. It verifies that the BVH joints agree with `video_results.npz` and that AMASS body and hand poses match the result file. It does not read or show the source video.

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m scripts.import_exmr_bvh_avatar `
  --bvh C:\Users\prott\Downloads\video.bvh `
  --amass C:\Users\prott\Downloads\video_amass.npz `
  --results C:\Users\prott\Downloads\video_results.npz `
  --name LOVE/video02
```

Open `http://127.0.0.1:5174/?preview=LOVE/video02&hands=8` and use **BVH full avatar**. The generated tracks are in `frontend/public/previews_exmr_avatar_only_v8/LOVE/video02/motion.json`. This is a skeleton retarget: avatar proportions differ from SMPL-X, so compare the rendered motion from multiple camera angles before using it as a final animation.
