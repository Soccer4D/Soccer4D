<h1 align="center"><img src="demo/mark.svg" alt="" width="32" height="32" align="absmiddle"> &nbsp;Soccer4D</h1>
<p align="center"><strong>Monocular Match Reconstruction via Specialist Perception and Vision-Language Reasoning</strong></p>
<p align="center">
  <a href="https://soccer4d.github.io/"><img src="docs/media/site.svg" alt="Project page" height="32" width="131" align="middle"></a>
  <a href="https://arxiv.org/abs/2612.42206"><img src="docs/media/paper.svg" alt="Paper (arXiv)" height="32" width="131" align="middle"></a>
  <a href="https://soccer4d.github.io/#interactive-examples"><img src="docs/media/play.svg" alt="Interactive demo" height="32" width="157" align="middle"></a>
  <a href="https://soccer4d.github.io/#video"><img src="docs/media/video.svg" alt="Video" height="32" width="85" align="middle"></a>
  <a href="https://soccer4d.github.io/#abstract"><img src="docs/media/summary.svg" alt="Abstract" height="32" width="103" align="middle"></a>
  &nbsp; <a href="README.zh-CN.md">简体中文</a>
</p>

**Soccer4D turns a single broadcast clip into a 3D replay.** Pause at a shot and move the camera behind the striker. The ball, the players and their body poses stay in sync with the original footage as you change viewpoints.

<p align="center">
  <a href="https://soccer4d.github.io/#video">
    <img width="100%" alt="Watch the Soccer4D 1080p 4D reconstruction and synced replay video" src="docs/media/di_maria_4d_cover_en.jpg">
  </a>
</p>

<p align="center"><a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#render-a-replay">Rendering</a> &nbsp;·&nbsp; <a href="#perception-model">Perception model</a> &nbsp;·&nbsp; <a href="#-benchmarks">Benchmarks</a> &nbsp;·&nbsp; <a href="#documentation">Documentation</a></p>

## Quick start

Reconstruct a pass or shot from a few seconds of your own footage. Choose a continuous shot with clear pitch markings.

Before you begin, [register for SMPL-X](https://smpl-x.is.tue.mpg.de/download.php) and review the [model license](https://smpl-x.is.tue.mpg.de/modellicense.html).

### 1. Install the environment

We tested this setup on Linux x86-64 with Python 3.10 and an NVIDIA driver compatible with CUDA 12.1. Install Git, Conda and curl, then run these commands in Bash. For other GPUs or drivers, choose compatible builds from the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
git clone https://github.com/Soccer4D/Soccer4D.git
cd Soccer4D
conda create -n soccer4d python=3.10 -y
conda activate soccer4d
python -m pip install -e ".[review]" torch==2.4.0 torchvision==0.19.0
python -m pip check
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); assert torch.cuda.is_available(), 'CUDA unavailable'"
python -m playwright install chromium
```

Run the remaining commands from the repository root. Visual review needs Chromium with WebGL2. MP4 export requires FFmpeg with `libx264`.

### 2. Download the reconstruction assets

**Download the perception model.** Create the directories below and save the [Soccer4D checkpoint](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) as `weights/soccer_yolo_unified.pt`.

```bash
mkdir -p weights/pnlcalib assets/smplx
```

**Get the remaining files from their providers.** Sign in to SMPL-X and extract the neutral model to the path in the table. The commands below download the calibration weights and mean parameters.

| Source | What to download | Destination |
| --- | --- | --- |
| [PnLCalib](https://github.com/mguti97/PnLCalib#weights) | [SV_kp](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp) and [SV_lines](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines) | `weights/pnlcalib/` |
| [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php) | Register, accept the applicable terms and extract the neutral **NPZ** model | `assets/smplx/SMPLX_NEUTRAL.npz` |
| [OpenMMLab](https://github.com/open-mmlab/mmhuman3d/blob/main/docs/getting_started.md) | [Mean pose and shape](https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz) (recommended) | `assets/smpl_mean_params.npz` |

```bash
PNL=https://github.com/mguti97/PnLCalib/releases/download/v1.0.0
curl -fL "$PNL/SV_kp" -o weights/pnlcalib/SV_kp
curl -fL "$PNL/SV_lines" -o weights/pnlcalib/SV_lines
curl -fL https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz \
  -o assets/smpl_mean_params.npz
```

**Build the default player.** Run this once from the repository root. It reads your local `SMPLX_NEUTRAL.npz` and writes `assets/appearance/smplx_pbr_mesh.bin`. The [unbranded kit template](web_template/kit_template.png) ships with the code. The default replay needs no portraits or jersey photos.

```bash
python scripts/build_player_mesh.py
```

<details>
<summary>Verify the six required files</summary>

Run this from the repository root. It prints only missing or empty files. To verify exact file versions, compare against the [SHA-256 checksums](docs/ASSETS.md#file-checksums).

```bash
for file in weights/soccer_yolo_unified.pt weights/pnlcalib/{SV_kp,SV_lines} \
            assets/smplx/SMPLX_NEUTRAL.npz assets/appearance/smplx_pbr_mesh.bin web_template/kit_template.png
do
  test -s "$file" || echo "Missing or empty: $file"
done
```

</details>

See the [asset checklist](docs/ASSETS.md#public-download-checklist) and [player appearance guide](docs/ASSETS.md#player-appearance). Use the Soccer4D checkpoint for joint prediction. [Training datasets](docs/DATASETS.md) are only needed for training or evaluation.

### 3. Run the reconstruction

Choose one of two entry points—both share the same calibration, perception, physics solver and visual review loop.

#### Option A: In Chat (recommended)

Open the repository with an agent that can inspect images and run commands. Send a short request with the path to your clip.

> Use the `soccer-3d-reconstruction` Skill to reconstruct `clip.mp4`, review player motion and ball contacts, save the review bundle and open a local preview.

<details>
<summary>Chinese prompt</summary>

> 请按 `soccer-3d-reconstruction` 重建 `clip.mp4`，复核重点球员的动作和触球，保存复现包并打开本地预览。

</details>

For numbered frames, give the folder and the original frame rate, such as `frames/` at 50 fps. To process part of a clip, include the first and last frame.

If the agent cannot find the Skill, ask it to read [SKILL.md](.agents/skills/soccer-3d-reconstruction/SKILL.md) in the cloned repository.

#### Option B: Via vision API

Copy the configuration once. Set the model and endpoint in the `example` profile and provide its `OPENAI_API_KEY` through your environment. The API route sends images to the configured provider and can incur charges. Use footage you have permission to share.

```bash
cp -n configs/vlm_api_config.example.yaml configs/vlm_api_config.yaml
```

For a short video, the script reads the frame rate automatically.

```bash
python scripts/api_reconstruct.py --video clip.mp4 --preview
```

For numbered images, supply the original frame rate.

```bash
python scripts/api_reconstruct.py --images-dir frames --fps 50 --preview
```

By default the script processes the entire clip. To limit it to the first 100 video frames, add `--frame-start 0 --frame-end 99`. Both endpoints count. Images use the frame numbers in their filenames.

#### Choose a correction limit in Chat or API

Both entry points enable visual review by default and allow **up to two corrections**. Omitting `--review-rounds` is equivalent to `--review-rounds 2`. Final read-only verification does not count toward the limit.

| API option | Optional Chat instruction | What happens after the first fit |
| --- | --- | --- |
| `--review-rounds 1` | Make one joint correction, then verify without editing. | Review the updated render and record any remaining issues without another fit. |
| `--review-rounds 2` (default) | Allow up to two corrections. | Review the updated render. If new evidence calls for changes, fit again and verify the result in a read-only pass. Otherwise the first review serves as final verification. |

<details>
<summary>Copy the API commands for either mode</summary>

**One joint correction**

```bash
python scripts/api_reconstruct.py --video clip.mp4 --review-rounds 1 --preview
```

**Up to two corrections (default)**

```bash
python scripts/api_reconstruct.py --video clip.mp4 --review-rounds 2 --preview
```

</details>

Both modes record unresolved issues and uncertain judgments in `qa/pose_audit.json`. For an initial reconstruction only, use `--no-visual-review`. See [API usage and costs](docs/VISUAL_REVIEW.md#estimate-api-usage).

<details>
<summary>How visual review works (both entry points)</summary>

The planner segments clips into windows of about 4.5 seconds with 1 second of overlap. Visual review uses windows of up to 60 frames. Ball close-ups cover every frame. Full-frame comparisons start with up to eight frames per window and add frames for players who appear briefly.

The `pose_sequence_*.jpg` pages follow selected players frame by frame, including multiple players around touches, saves and overlaps. The reviewer compares head close-ups and full-body motion, requests detail when needed and records `pose_checks` for each target. Review stops when a round makes no changes. If the last round changes the fit, one read-only pass runs over windows with pose targets. See the [review guide](docs/VISUAL_REVIEW.md) for examples and coverage limits.

</details>

### 4. Inspect the result

Chat opens a preview. With `--preview`, open the local URL printed by the script and press `Ctrl+C` to stop the server. Forward that port if you are working remotely. Omit `--preview` for batch jobs.

Each API run creates a fresh directory under `outputs/`. In the examples below, replace `outputs/clip` with the printed directory. Find the replay in `web/` and the saved review in `review_bundle/`. See [how to resume](docs/VISUAL_REVIEW.md#resume-an-interrupted-api-review) or [tune parallel execution](docs/GUIDE.md#parallel-execution-and-timing).

<details>
<summary>Reopen your replay and inspect the exported files</summary>

Point the server at the reviewed `web/` directory and open [localhost:8739](http://127.0.0.1:8739/).

```bash
python -m http.server 8739 --bind 127.0.0.1 --directory outputs/clip/web
```

| In the reviewed output directory | What to check |
| --- | --- |
| `web/` and `qa/` | Match frame IDs and timing to the source. Check foot–ball contact, occlusions and identities at segment boundaries. |
| `reconstruct_summary.json` and `review_run.json` | Inspect depth warnings, the median reprojection error with its observation count, and the changes made in each pass. |
| `qa/pose_audit.json` | Check the [final pose status](docs/VISUAL_REVIEW.md#check-the-final-poses), missing frames and targets, unresolved errors and uncertain judgments. |
| `web/tracks.csv` and `web/camera.json` | Ball rows distinguish `visible`, `estimated` and `offscreen`. Player positions are marked `ground_estimate`. The camera file contains per-frame parameters. |
| `web/scene.glb` | Open the exported animation in a glTF viewer. The glTF camera uses a pinhole model. |
| `review_bundle/` | Keep this with the original frames and code revision for later reproduction. |

</details>

## Render a replay

WebGL, Blender Standard (`v1`) and Blender Cinematic (`raytrace`) use the same player motion, ball trajectory and cameras. Switching renderers requires no new reconstruction. To capture the WebGL replay, use the reviewed `web/` directory.

```bash
python scripts/render_webgl.py --web-dir outputs/clip/web --out-mp4 outputs/clip/replay.mp4
```

<details>
<summary>Render both Blender versions</summary>

Install Blender 4.2 and FFmpeg. This example uses GPU 0, downloads the stadium textures and prepares the player mesh and textures on a copy of the replay. See [player appearance](docs/ASSETS.md#player-appearance) to customize the default kits.

```bash
mkdir -p assets/stadium
STADIUM=https://raw.githubusercontent.com/Soccer4D/soccer4d.github.io/04c808c27ab393c046a55572ec3c8f552011aebf/assets/clips/stadium
curl -fL "$STADIUM/lusail_led.png" -o assets/stadium/lusail_led_v21.png
curl -fL "$STADIUM/stands.png" -o assets/stadium/wc2022_crowd_stands.png
```

Set `BLENDER_BIN` to your Blender executable. Work on a copy to preserve the reviewed result.

```bash
export BLENDER_BIN=/path/to/blender
python -c "import shutil; shutil.copytree('outputs/clip/web', 'outputs/presentation/web')"
python scripts/upgrade_appearance.py --web-dir outputs/presentation/web --theme auto
```

```bash
python scripts/render_blender.py --renderer v1 --web-dir outputs/presentation/web \
  --out-dir outputs/presentation/v1 --out-mp4 outputs/presentation/v1.mp4 --gpus 0
```

```bash
python scripts/render_blender.py --renderer raytrace --web-dir outputs/presentation/web \
  --out-dir outputs/presentation/raytrace --out-mp4 outputs/presentation/raytrace.mp4 --gpus 0
```

See the [rendering guide](docs/BLENDER_RENDERING.md) for stadium themes, camera options and multi-GPU rendering.

</details>

## Perception model

The unified Soccer4D perception model (`weights/soccer_yolo_unified.pt`, YOLO11x-P2 backbone) jointly predicts **4-class 2D detections** (`ball`, `player`, `goalkeeper`, `referee`), **3D SMPL-X player meshes**, and **monocular 3D ball height** from a single checkpoint. You can run it directly on images or videos without the full reconstruction pipeline, or train it using the two-stage recipe below.

### 1. Training datasets and downloads

Stage 1 trains the 4-class detector and 3D SMPL-X mesh head on three public datasets; Stage 2 freezes Stage 1 and trains the causal 3D ball-height head on broadcast or multi-camera 3D ball data (keep all datasets outside Git):

| Dataset | Training role & supervision | How to obtain | Local directory |
| --- | --- | --- | --- |
| [WorldPose](https://eth-ait.github.io/WorldPoseDataset/) | Stage 1: 2D person boxes & 3D SMPL-X meshes | Submit the data request and accept the footage agreement on the [WorldPose project page](https://eth-ait.github.io/WorldPoseDataset/), then place `split_assignment.json`, `splits/training_supervised.txt`, `frames/<clip>/` and `annotations/<clip>/`. | `data/worldpose/data/worldpose_full_20261013/` (or set `SOCCER4D_WORLDPOSE_ROOT`) |
| [SoccerNet-v3](https://www.soccer-net.org/data) | Stage 1: broadcast 2D person & ball detection | Register and accept the NDA on the [SoccerNet data page](https://www.soccer-net.org/data), then download the v3 images and `Labels-v3.json` following the official `SoccerNetDownloader` instructions. | `data/soccernet_v3/` |
| [ISSIA-CNR Soccer](https://pspagnolo.jimdofree.com/download/) | Stage 1 (2D det) & Stage 2 (3D ball height) | Download the 6-camera videos (`original/videos`) and ViPER XGTF annotations (`original/annotations`) from the [ISSIA-CNR download page](https://pspagnolo.jimdofree.com/download/) (plus `ISSIA-3D.csv` and `issia_calibration.json` from [SoccerNet-v3D v1.0.0](https://github.com/mguti97/SoccerNet-v3D/releases/tag/v1.0.0) for ball-height training). | `data/issia_soccer/` |
| **Dual-View Broadcast** *(in-house)* | Stage 2: broadcast 3D ball height (7 matches, 860 clips, 930k frames) | Not redistributed due to broadcast rights. Replicate with synchronized broadcast + tactical footage using the triangulation method below, or train Stage 2 on public ISSIA-CNR Soccer. | — |

**How 3D ball positions are annotated (Dual-View Broadcast).** Each match pairs the main broadcast feed with a synchronized wide tactical camera (7 matches; 5 / 1 / 1 train / val / test split giving 45,461 / 8,274 / 3,708 valid 25-frame 3D ball windows). Both views are calibrated onto the same pitch coordinate system with [PnLCalib](https://github.com/mguti97/PnLCalib), the 2D ball center is detected in both views using the SoccerNet-v3D detector, and the paired calibrated viewing rays are triangulated (following [SoccerNet-v3D](https://github.com/mguti97/SoccerNet-v3D)) to recover metric 3D ball coordinates and heights automatically.

**Pretrained backbone & teacher models (for training).** `YOLO11x` and the `SoccerNet-v3D` ball detectors are standard Ultralytics checkpoints (`ultralytics` is already installed via `pip`, so only the `.pt` files are needed). `SoccerMaster` is not distributed as a `pip` package, so its repository must be cloned alongside its checkpoint so the pipeline can import its model definition.

| Model | Purpose | What to prepare | Local path |
| --- | --- | --- | --- |
| [YOLO11x](https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11x.pt) | Backbone transfer learning (& optional referee gating) | `.pt` weights only | `weights/yolo11x.pt` |
| [SoccerNet-v3D](https://github.com/mguti97/SoccerNet-v3D/releases/tag/v1.0.0) | 2D ball pseudo-labels (broadcast & ISSIA) | `.pt` weights only | `weights/yolo-sn-ball-opt.pt`, `weights/yolo-issia-ball-opt.pt` |
| [SoccerMaster](https://github.com/haolinyang-hlyang/SoccerMaster) | Person role pseudo-labels (`player` / `goalkeeper` / `referee`) | Clone repo + download [HF checkpoint](https://huggingface.co/xleprime/SoccerMaster) (SigLIP2 config is auto-generated) | Code: `third_party/SoccerMaster` (or `SOCCER4D_SOCCERMASTER_ROOT`); weights: `weights/soccermaster/` |

```bash
# Download the three YOLO checkpoints
mkdir -p weights
curl -fL https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11x.pt -o weights/yolo11x.pt
SN3D=https://github.com/mguti97/SoccerNet-v3D/releases/download/v1.0.0
curl -fL "$SN3D/yolo-sn-ball-opt.pt" -o weights/yolo-sn-ball-opt.pt
curl -fL "$SN3D/yolo-issia-ball-opt.pt" -o weights/yolo-issia-ball-opt.pt

# Clone SoccerMaster code (and place weights from https://huggingface.co/xleprime/SoccerMaster under weights/soccermaster/)
git clone --depth 1 https://github.com/haolinyang-hlyang/SoccerMaster.git third_party/SoccerMaster
```

### 2. Train the model

First run the reproducible pseudo-label pipeline (`soccer_recon.perception.pseudo_label_pipeline`) to project WorldPose SMPL-X boxes, verify ISSIA camera alignment, and generate harmonized 4-class labels across all three public datasets. Then build the unified index and train the joint detector + 3D SMPL-X mesh head. Batches from `issia_soccer` and `soccernet_v3` update only the detector, while `worldpose` batches jointly update the detector and 3D mesh head.

```bash
# 1) Generate harmonized pseudo-labels & WorldPose 3D->2D GT boxes
python -m soccer_recon.perception.pseudo_label_pipeline.precompute_worldpose_gt \
  --worldpose-root data/worldpose/data/worldpose_full_20261013
python -m soccer_recon.perception.pseudo_label_pipeline.verify_issia_alignment \
  --issia-root data/issia_soccer
python -m soccer_recon.perception.pseudo_label_pipeline.run_pseudo_labels \
  --mode public --num-gpus 8
# Optional: audit outputs (manifest.json) and build visual inspection samples
python -m soccer_recon.perception.pseudo_label_pipeline.run_pseudo_labels --mode summarize

# 2) Prepare the unified train/val/test index
python -m soccer_recon.perception.data.prepare_index \
  --out-dir outputs/data_index \
  --issia-root data/issia_soccer \
  --soccernet-root data/soccernet_v3 \
  --worldpose-root data/worldpose/data/worldpose_full_20261013

# 3) Train Stage 1 detector + 3D SMPL-X mesh head (single GPU)
python -m soccer_recon.perception.train \
  --index-dir outputs/data_index \
  --pretrained-yolo11x weights/yolo11x.pt \
  --run-dir outputs/soccer_yolo/exp1 --device cuda:0

# Or multi-GPU DDP (e.g. 8 GPUs)
torchrun --nproc_per_node=8 -m soccer_recon.perception.train \
  --index-dir outputs/data_index \
  --pretrained-yolo11x weights/yolo11x.pt \
  --run-dir outputs/soccer_yolo/exp1
```

See [docs/DATASETS.md](docs/DATASETS.md) for per-dataset modes (`public-issia`, `public-snv3`, `public-wp`, `verify`), visual inspection (`build_viz_webapp`), and environment variable overrides.

<details>
<summary>Train the ball-height head (ISSIA-Soccer) and export a unified checkpoint</summary>

Extract frozen detector features on ISSIA-Soccer using a training checkpoint (`last.pt`), train the 3-seed ball-height ensemble, and merge everything into a single SMPL-X-free inference checkpoint.

```bash
CKPT=outputs/soccer_yolo/exp1/last.pt
CACHE=outputs/cache/ball_height/issia_soccer

python -m soccer_recon.perception.ball_height_cache \
  --dataset issia_soccer --checkpoint "$CKPT" --cache-root "$CACHE"

python -m soccer_recon.perception.train_ball_height \
  --dataset issia_soccer --name issia_height \
  --checkpoint "$CKPT" --cache-root "$CACHE" --eval-test

python -m soccer_recon.perception.export_unified \
  --base-checkpoint "$CKPT" \
  --height-exp-dir outputs/soccer_yolo/ball_height/issia_soccer/issia_height \
  --output weights/soccer_yolo_unified.pt
```

</details>

### 3. Standalone inference

Run `weights/soccer_yolo_unified.pt` directly on a single image, a numbered frame directory (`--mode sequence`), or a video (`--mode video`) to produce compact JSON/JSONL predictions and optional overlay visualizations.

```bash
# Single image: 2D detection + 3D SMPL-X mesh + ball height + PnLCalib + visualization
python -m soccer_recon.perception.infer_unified \
  --mode image \
  --checkpoint weights/soccer_yolo_unified.pt \
  --input /path/to/frame.jpg \
  --output outputs/perception/frame_pred.json \
  --save-vis outputs/perception/frame_vis.jpg \
  --run-pnlcalib

# Video (use --mode sequence for a directory of numbered frames)
python -m soccer_recon.perception.infer_unified \
  --mode video \
  --checkpoint weights/soccer_yolo_unified.pt \
  --input /path/to/clip.mp4 \
  --output outputs/perception/clip_pred.jsonl \
  --save-vis outputs/perception/clip_vis.mp4 \
  --run-pnlcalib
```

Pass `--disable-mesh` for faster 2D-only detection, or omit `--run-pnlcalib` if you do not need camera calibration and world-space 3D ball/player projection.

## 📊 Benchmarks

Detection results show AP / AR (%). **Bold** marks the best values, including ties. A dash (—) means no result was reported.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Model</th>
      <th colspan="2">⚽ Ball detection<br>AP<sub>50</sub> / AR<sub>50</sub>@3 ↑</th>
      <th colspan="3">🏃 Person detection<br>AP<sub>50</sub> / AR<sub>50</sub>@100 ↑</th>
      <th rowspan="2">FPS&nbsp;↑</th>
    </tr>
    <tr><th nowrap>SoccerNet-v3D</th><th nowrap>GSR-2025</th><th nowrap>SoccerNet-v3</th><th nowrap>WorldPose</th><th nowrap>GSR-2025</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="7" align="left">Zero-shot detectors · COCO</th></tr>
    <tr><td align="left" nowrap>YOLOv8x</td><td align="center">22.2&#8239;/&#8239;44.7</td><td align="center">29.2&#8239;/&#8239;48.4</td><td align="center">87.6&#8239;/&#8239;94.7</td><td align="center">94.1&#8239;/&#8239;97.6</td><td align="center">89.3&#8239;/&#8239;93.9</td><td align="center">83.8</td></tr>
    <tr><td align="left" nowrap>YOLO11x</td><td align="center">17.5&#8239;/&#8239;42.5</td><td align="center">31.0&#8239;/&#8239;49.3</td><td align="center">86.7&#8239;/&#8239;94.9</td><td align="center">93.8&#8239;/&#8239;97.8</td><td align="center">89.8&#8239;/&#8239;94.4</td><td align="center">82.8</td></tr>
    <tr><td align="left" nowrap>YOLO26x</td><td align="center">34.8&#8239;/&#8239;53.4</td><td align="center">35.1&#8239;/&#8239;52.7</td><td align="center">86.0&#8239;/&#8239;94.9</td><td align="center">94.3&#8239;/&#8239;97.9</td><td align="center">90.3&#8239;/&#8239;<strong>94.5</strong></td><td align="center">89.6</td></tr>
    <tr><td align="left" nowrap>RT-DETR-X</td><td align="center">31.2&#8239;/&#8239;45.1</td><td align="center">22.7&#8239;/&#8239;40.7</td><td align="center">87.8&#8239;/&#8239;<strong>96.0</strong></td><td align="center">92.0&#8239;/&#8239;96.5</td><td align="center">87.5&#8239;/&#8239;92.4</td><td align="center"><strong>178.4</strong></td></tr>
    <tr><th colspan="7" align="left">Soccer-specific models</th></tr>
    <tr><td align="left" nowrap>YOLO-SN-Ball</td><td align="center">59.2&#8239;/&#8239;70.5</td><td align="center">36.5&#8239;/&#8239;53.6</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">119.2</td></tr>
    <tr><td align="left" nowrap>YOLO-SN-Ball-Opt</td><td align="center"><strong>83.7</strong>&#8239;/&#8239;<strong>90.9</strong></td><td align="center"><strong>38.8</strong>&#8239;/&#8239;56.2</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">116.9</td></tr>
    <tr><td align="left" nowrap>SoccerMaster</td><td align="center">—</td><td align="center">—</td><td align="center">78.9&#8239;/&#8239;87.2</td><td align="center">93.5&#8239;/&#8239;97.8</td><td align="center"><strong>92.2</strong>&#8239;/&#8239;94.2</td><td align="center">36.2</td></tr>
    <tr><th colspan="7" align="left">Unified perception</th></tr>
    <tr><td align="left" nowrap><strong>Soccer4D</strong></td><td align="center">68.5&#8239;/&#8239;83.6</td><td align="center">31.8&#8239;/&#8239;<strong>56.7</strong></td><td align="center"><strong>94.0</strong>&#8239;/&#8239;<strong>96.0</strong></td><td align="center"><strong>96.7</strong>&#8239;/&#8239;<strong>98.6</strong></td><td align="center">90.5&#8239;/&#8239;93.7</td><td align="center">64.0</td></tr>
  </tbody>
</table>

We measured throughput on a single NVIDIA A800 at each model’s input resolution (Table 2).

<details>
<summary><strong>3D player meshes · WorldPose</strong></summary>

<table>
  <thead><tr><th align="left">Method</th><th>Coverage (%) ↑</th><th>MPJPE (mm) ↓</th><th>PVE (mm) ↓</th><th>Pelvis error (m) ↓</th></tr></thead>
  <tbody>
    <tr><td align="left" nowrap>HMR&nbsp;2.0</td><td align="center"><strong>99.3</strong></td><td align="center">79.2</td><td align="center">—</td><td align="center">3.67</td></tr>
    <tr><td align="left" nowrap>SMPLer-X-B32</td><td align="center"><strong>99.3</strong></td><td align="center">79.9</td><td align="center">98.2</td><td align="center">4.05</td></tr>
    <tr><td align="left" nowrap>SAT-HMR</td><td align="center">79.0</td><td align="center">120.3</td><td align="center">—</td><td align="center">6.11</td></tr>
    <tr><td align="left" nowrap><strong>Soccer4D</strong></td><td align="center">99.2</td><td align="center"><strong>38.9</strong></td><td align="center"><strong>44.2</strong></td><td align="center"><strong>1.44</strong></td></tr>
  </tbody>
</table>

Full WorldPose test set, 13,141 frames (Table 3). Only Soccer4D used WorldPose supervision during training.

</details>

<details>
<summary><strong>Ball height · Dual-View Broadcast</strong></summary>

<table>
  <thead><tr><th align="left">Method</th><th>Overall MAE (m) ↓</th><th>Low MAE (m) ↓</th><th>High MAE (m) ↓</th></tr></thead>
  <tbody>
    <tr><td align="left" nowrap>Fixed&nbsp;0.11&nbsp;m</td><td align="center">0.385</td><td align="center"><strong>0.093</strong></td><td align="center">1.562</td></tr>
    <tr><td align="left" nowrap><strong>Soccer4D</strong></td><td align="center"><strong>0.217</strong></td><td align="center">0.128</td><td align="center"><strong>0.574</strong></td></tr>
    <tr><td align="left" nowrap>Codex</td><td align="center">0.227</td><td align="center">0.119</td><td align="center">0.665</td></tr>
  </tbody>
</table>

Mean absolute error before trajectory fitting on 3,528 valid frames from one held-out match. High balls have a reference height above 0.50 m (701 frames). Codex used GPT 6.3 Astra (Table 4).

</details>

<details>
<summary><strong>3D ball localization · ISSIA-Soccer</strong></summary>

<table>
  <thead><tr><th align="left">Method</th><th>Covered ↑</th><th>R@1 m (%) ↑</th><th>Mean error (m) ↓</th><th>P90 error (m) ↓</th></tr></thead>
  <tbody>
    <tr><td align="left" nowrap><strong>Soccer4D</strong></td><td align="center">551</td><td align="center">13.7</td><td align="center">3.195</td><td align="center">5.840</td></tr>
    <tr><td align="left" nowrap>Codex</td><td align="center"><strong>702</strong></td><td align="center">86.8</td><td align="center">0.374</td><td align="center">0.705</td></tr>
    <tr><td align="left" nowrap>Fit-g</td><td align="center">271</td><td align="center">35.1</td><td align="center">0.349</td><td align="center">0.849</td></tr>
    <tr><td align="left" nowrap>Fusion&nbsp;+&nbsp;review</td><td align="center"><strong>702</strong></td><td align="center"><strong>90.1</strong></td><td align="center"><strong>0.326</strong></td><td align="center"><strong>0.613</strong></td></tr>
  </tbody>
</table>

Coverage and recall use all 706 annotations. Missing predictions count as misses. Mean and P90 errors use the 265 annotations covered by all four methods. Fit-g and fusion use events identified by Codex (GPT 6.3 Astra, Table 5).

</details>

## Documentation

| Task | Guide |
| --- | --- |
| Set up a reconstruction | [Workspace Skill](.agents/skills/soccer-3d-reconstruction/SKILL.md) · [Models and assets](docs/ASSETS.md) |
| Follow the pipeline | [Stages and intermediate files](docs/GUIDE.md) · [Training data](docs/DATASETS.md) |
| Export a replay | [WebGL and Blender](docs/BLENDER_RENDERING.md) |

<details>
<summary>Source layout and tests</summary>

The [pipeline guide](docs/GUIDE.md) explains the stages and intermediate files. The implementation is under [`soccer_recon/`](soccer_recon/), command-line entry points are under [`scripts/`](scripts/) and regression tests are under [`tests/`](tests/). To run the tests in the environment above, use the following commands.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q -rs tests/
```

</details>

## Citation

If you use Soccer4D in your research, please cite [our paper](https://arxiv.org/abs/2612.42206).

```bibtex
@misc{wang2026soccer4d,
  title         = {{Soccer4D}: Monocular Match Reconstruction via Specialist Perception and Vision-Language Reasoning},
  author        = {Yudian Wang and Renzhi Tian and Kaiwen Duan and Jiacheng Shao and
                   Xinyue Huo and Pengfei Chen and Jiannan Ge and Yunning Cao and
                   Sida He and Lingxi Xie and Honggang Qi and Qi Tian},
  year          = {2026},
  eprint        = {2612.42206},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2612.42206}
}
```

## License

Original Soccer4D code is licensed under [MITNC-1.0](LICENSE). [Third-party code](third_party/README.md), models and data are subject to their [respective terms](docs/DATASETS.md#distribution-boundaries).
