<h1 align="center"><img src="demo/mark.svg" alt="" width="32" height="32" align="absmiddle"> &nbsp;Soccer4D</h1>
<p align="center"><strong>Monocular Match Reconstruction via Specialist Perception and Vision-Language Reasoning</strong></p>
<p align="center">
  <a href="https://soccer4d.github.io/"><img src="docs/media/site.svg" alt="Project page" height="32" width="131" align="middle"></a>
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

<p align="center"><a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#render-a-replay">Rendering</a> &nbsp;·&nbsp; <a href="#-benchmarks">Benchmarks</a> &nbsp;·&nbsp; <a href="#documentation">Documentation</a></p>

## Quick start

Reconstruct a pass or shot from a few seconds of your own footage. Choose a continuous shot with clear pitch markings.

Before installing, make sure you can obtain the [three project files](#2-download-the-reconstruction-assets) and register for an [SMPL-X account](https://smpl-x.is.tue.mpg.de/download.php).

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

Run the remaining commands from the repository root. Inference defaults to `cuda:0`. Visual review needs Chromium with WebGL2. MP4 export requires FFmpeg with `libx264`.

### 2. Download the reconstruction assets

**Download the three Soccer4D files.** All project release assets are hosted in the [Soccer4D Google Drive folder](https://drive.google.com/drive/folders/1oxBWjVeRZTNkafQ44z5cCdevAW8G9NPA?usp=drive_link) (the three required files are under `required/`). Create the target folders first, then download and place them at the paths below.

```bash
mkdir -p weights assets/appearance
```

| Soccer4D file | Save under the repository root |
| --- | --- |
| [soccer_yolo_unified.pt](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) — joint model for detection, player meshes and ball height | `weights/soccer_yolo_unified.pt` |
| [smplx_pbr_mesh.bin](https://drive.google.com/file/d/10jA_dFTBmqlo6VgycwQP1DBS0HVqmPUv/view?usp=drive_link) — player PBR mesh | `assets/appearance/smplx_pbr_mesh.bin` |
| [kit_template.png](https://drive.google.com/file/d/1a4WJgsNBesk9FXg3DwUNy4792HfnVgur/view?usp=drive_link) — base player kit template | `assets/appearance/kit_template.png` |

**Get the remaining files from their original providers.** The commands below download the two single-view calibration models and the recommended mean parameters. The SMPL-X body model requires a separate login.

| Source | What to download | Destination |
| --- | --- | --- |
| [PnLCalib](https://github.com/mguti97/PnLCalib#weights) | [SV_kp](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp) and [SV_lines](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines) | `weights/pnlcalib/` |
| [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php) | Register, accept the applicable terms and extract the neutral **NPZ** model | `assets/smplx/SMPLX_NEUTRAL.npz` |
| [OpenMMLab](https://github.com/open-mmlab/mmhuman3d/blob/main/docs/getting_started.md) | [Mean pose and shape](https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz) (recommended) | `assets/smpl_mean_params.npz` |

```bash
mkdir -p weights/pnlcalib assets/smplx
PNL=https://github.com/mguti97/PnLCalib/releases/download/v1.0.0
curl -fL "$PNL/SV_kp" -o weights/pnlcalib/SV_kp
curl -fL "$PNL/SV_lines" -o weights/pnlcalib/SV_lines
curl -fL https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz \
  -o assets/smpl_mean_params.npz
```

<details>
<summary>Verify the six required files</summary>

Run this from the repository root. It prints only missing or empty files. To verify exact file versions, compare against the [SHA-256 checksums](docs/ASSETS.md#file-checksums).

```bash
for file in weights/soccer_yolo_unified.pt weights/pnlcalib/{SV_kp,SV_lines} \
            assets/smplx/SMPLX_NEUTRAL.npz assets/appearance/{smplx_pbr_mesh.bin,kit_template.png}
do
  test -s "$file" || echo "Missing or empty: $file"
done
```

</details>

See [docs/ASSETS.md](docs/ASSETS.md#public-download-checklist) for the complete public download checklist, including optional [Blender rendering assets](#render-a-replay) (`face_library/` and stadium textures) and the [optional 2D pose model](docs/ASSETS.md#optional-2d-pose-model) for pose comparison. A standard YOLO checkpoint cannot replace the Soccer4D joint model. [Training datasets](docs/DATASETS.md) are only needed for training or evaluation.

### 3. Reconstruct in Chat (recommended)

Open the repository with an agent that can inspect images and run commands. Fill in the video path, first frame, last frame and original frame rate, then send the prompt.

> Follow the `soccer-3d-reconstruction` Skill to reconstruct a 3D soccer scene from frame `<start>` through frame `<end>` of `<video or frame directory>` at `<fps>` fps. Compare the original footage, predicted skeletons and broadcast-camera renders window by window. Complete two rounds of visual review, save the reproducibility bundle and start a local web preview.

<details>
<summary>Chinese prompt</summary>

> 请按照 `soccer-3d-reconstruction` Skill 重建 `<视频或帧目录>` 第 `<起始帧>` 到 `<结束帧>` 帧（`<fps>` fps）的 3D 足球场景。逐窗对比原画、预测骨架与原机位渲染，完成两轮视觉复核，保存复现包并启动本地网页预览。

</details>

Frame ranges include both endpoints. Video indices start at 0. For an image sequence, use the frame IDs in the filenames. For example, frames 0–99 at 25 fps cover four seconds.

If the agent cannot find the Skill, ask it to read [SKILL.md](.agents/skills/soccer-3d-reconstruction/SKILL.md) in the cloned repository.

<details>
<summary>How the agent reviews the reconstruction</summary>

The agent plans segments of about 4.5 seconds with 1 second of overlap. Visual review then uses windows of up to 60 frames. Ball close-ups cover every frame. Full-frame comparison starts with up to eight frames per window and automatically adds frames for players whose brief appearances would otherwise be missed. The reviewer can request more detail. Review can end early if a round produces no changes. See `review_run.json` for the actual rounds and the [review protocol](.agents/skills/soccer-3d-reconstruction/visual-review.md) for the evidence format.

</details>

<details>
<summary>Run the pipeline with a vision API instead</summary>

Copy the configuration once. Set the model and endpoint in the `example` profile and provide its `OPENAI_API_KEY` through your environment. The API route sends images to the configured provider and can incur charges. Use footage you have permission to share.

```bash
cp -n configs/vlm_api_config.example.yaml configs/vlm_api_config.yaml
```

After configuring the provider, run the following command for the first 100 frames of a 25 fps clip. For numbered images, replace `--video /path/to/clip.mp4` with `--images-dir /path/to/frames` and adjust the frame IDs.

```bash
python scripts/api_reconstruct.py \
  --config configs/vlm_api_config.yaml --model-name example \
  --video /path/to/clip.mp4 --frame-start 0 --frame-end 99 --fps 25 \
  --work-dir outputs/clip --visual-review \
  --review-window 60 --review-rounds 2 --review-steps 260
```

The initial solve is in `outputs/clip/initial/`. The reviewed result is in `outputs/clip/web/`. To resume an interrupted review, use `--review-base outputs/clip/initial` with the same work directory and review settings, omitting the raw input and frame options. See `api_usage.json` for the request count.

</details>

### 4. Inspect the result

The agent opens a preview of your replay. Compare the original and reconstructed views, then rotate the camera to check where the foot meets the ball.

<details>
<summary>Reopen your replay and inspect the exported files</summary>

To reopen it, point the server at the reviewed `web/` directory reported by the agent. For the API example above, run the command below and open [localhost:8739](http://127.0.0.1:8739/).

```bash
python -m http.server 8739 --bind 127.0.0.1 --directory outputs/clip/web
```

| In the reviewed output directory | What to check |
| --- | --- |
| `web/` and `qa/` | Match frame IDs and timing to the source. Check foot–ball contact, occlusions and identities at segment boundaries. |
| `reconstruct_summary.json` and `review_run.json` | Inspect depth warnings, the median reprojection error with its observation count, and the changes made in each pass. |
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

Install Blender 4.2 and FFmpeg. This example uses GPU 0 and the [appearance upgrade](scripts/upgrade_appearance.py), which also needs the [face textures from pack 03](docs/ASSETS.md#player-appearance) (**External link pending**). Download the World Cup boards and stands from the website repository below, or [extract pack 04](docs/ASSETS.md#stadium-textures) if you already have it.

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
| Check or reproduce a result | [Review protocol](.agents/skills/soccer-3d-reconstruction/visual-review.md) · [Reproduction guide](docs/VISUAL_REVIEW.md) |
| Export a replay | [WebGL and Blender](docs/BLENDER_RENDERING.md) |

<details>
<summary>Source layout and tests</summary>

The [pipeline guide](docs/GUIDE.md) explains the stages and intermediate files. The implementation is under [`soccer_recon/`](soccer_recon/), command-line entry points are under [`scripts/`](scripts/) and regression tests are under [`tests/`](tests/). To run the tests in the environment above, use the following commands.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q -rs tests/
```

</details>

## License

Original Soccer4D code is licensed under [MITNC-1.0](LICENSE). [Third-party code](third_party/README.md), models and data are subject to their [respective terms](docs/DATASETS.md#distribution-boundaries).
