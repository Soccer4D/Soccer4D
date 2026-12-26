<h1 align="center">Soccer4D</h1>
<p align="center"><strong>Monocular Match Reconstruction via Specialist Perception and Vision-Language Reasoning</strong></p>
<p align="center">
  <a href="https://soccer4d.github.io/">Project page</a> ·
  <a href="https://soccer4d.github.io/#video">Project video</a> ·
  <a href="https://soccer4d.github.io/#interactive-examples">Interactive demo</a> ·
  <a href="https://soccer4d.github.io/#abstract">Abstract</a> ·
  <a href=".agents/skills/soccer-3d-reconstruction/SKILL.md">Reconstruction Skill</a> ·
  <a href="README.zh-CN.md">简体中文</a>
</p>

**Soccer4D turns a single broadcast clip into a 3D replay you can explore over time.** It estimates the ball’s path and each player’s position and body pose in the same pitch coordinates. Pause at a shot, rotate behind the striker, and check where the ball was relative to the kicking foot. The broadcast and the 3D scene stay on the same frame.

<p align="center">
  <a href="https://soccer4d.github.io/#video">
    <img width="100%" alt="Watch the Soccer4D 1080p 4D reconstruction and synced replay video" src="docs/media/di_maria_4d_cover_en.jpg">
  </a>
</p>

**Try it in your browser.** Open [the volley at frame 114](https://soccer4d.github.io/?scene=2&frame=114&camera=orig#interactive-examples). Step through the contact, then drag the 3D view to see the spacing between players. Explore [3D player meshes](https://soccer4d.github.io/#motion) or scrub the [ball-height curve](https://soccer4d.github.io/#trajectory) to track a high pass during a counterattack. All four examples run in a WebGL2 browser without installing models.

## How Soccer4D reconstructs a play

**Did the player touch the ball?** In the 50 fps example from the paper, the ball leaves a player’s foot at frame 062. At frame 096 it overlaps another player in the image. The surrounding frames show no touch. The next contact is a left-footed volley at frame 104. The ball stays in flight for 0.84 seconds. Splitting it at frame 096 would introduce a false change of motion.

1. **Calibrate the camera.** Pitch markings link image pixels to positions on the field. Tracked background features bridge short gaps in calibration.
2. **Estimate players and ball.** A shared network detects people and the ball, estimates SMPL-X body meshes and predicts ball height. Tracking connects observations across frames.
3. **Identify contacts and solve motion.** A vision-language model (VLM) uses frames, close-ups and motion cues to locate touches and bounces. Soccer4D fits physics models to suitable flights and rolls, combines them with the image track and height estimates, and uses reliable contact positions to refine the striking leg.
4. **Render and review.** The agent compares the broadcast with projected skeletons and a WebGL render from the broadcast camera. It revisits ambiguous contacts, occlusions and identity changes, then checks the revised motion from another angle.

A close match in the broadcast view can still hide a depth error. At a shallow camera angle, a small error in ball height can shift its estimated position by several metres. Check occluded intervals and depth warnings before using the exported tracks for analysis.

## Choose a starting point

| Goal | What you need |
| --- | --- |
| [Explore four plays online](https://soccer4d.github.io/#interactive-examples) | A browser with WebGL2. No setup or API key. |
| [Reconstruct a new clip](#reconstruct-your-own-clip) | [Three project files and the upstream models](#2-download-the-reconstruction-assets), plus a vision-capable agent or API. |
| [Replay a saved reconstruction](#replay-a-saved-reconstruction) | A review bundle and its matching source frames. No new model calls. |
| [Run the demos locally](#run-the-demos-locally) | The [website repository](https://github.com/Soccer4D/soccer4d.github.io) for the four online plays, or pack 05 for the separate six-scene gallery. |

## Reconstruct your own clip

Choose one continuous shot with visible pitch markings. For a first run, use a few seconds around a pass or shot. Keep the original frame rate and use a fresh output directory for each run.

### 1. Install the environment

This example uses Linux, Bash and Python 3.10. Run subsequent commands from the repository root. Inference defaults to `cuda:0`. Use PyTorch and torchvision builds compatible with your GPU and driver. Visual review requires Chromium with WebGL2. Install FFmpeg for video export.

```bash
git clone https://github.com/Soccer4D/Soccer4D.git
cd Soccer4D
conda create -n soccer4d python=3.10 -y
conda activate soccer4d
python -m pip install -e ".[review]"
python -m playwright install chromium
```

### 2. Download the reconstruction assets

**Download the three Soccer4D files.** All project release assets are hosted in the [Soccer4D Google Drive folder](https://drive.google.com/drive/folders/1oxBWjVeRZTNkafQ44z5cCdevAW8G9NPA?usp=drive_link). You need the three files below for a new clip. If you only want to explore a match, [open the four replays](https://soccer4d.github.io/#interactive-examples) or [run them locally](#run-the-demos-locally) without any model downloads.

| Soccer4D file | Save under the repository root |
| --- | --- |
| [soccer_yolo_unified.pt](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) — joint model for detection, player meshes and ball height | `weights/soccer_yolo_unified.pt` |
| [smplx_pbr_mesh.bin](https://drive.google.com/file/d/10jA_dFTBmqlo6VgycwQP1DBS0HVqmPUv/view?usp=drive_link) — player PBR mesh | `assets/appearance/smplx_pbr_mesh.bin` |
| [kit_template.png](https://drive.google.com/file/d/1a4WJgsNBesk9FXg3DwUNy4792HfnVgur/view?usp=drive_link) — base player kit template | `assets/appearance/kit_template.png` |

Create the folders below, then place the three files at the paths above.

```bash
mkdir -p weights assets/appearance
```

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
<summary>Check the six required files or use existing RC3 archives</summary>

Run this from the repository root. It prints only missing or empty files. For exact versions, compare the [individual SHA-256 checksums](docs/ASSETS.md#file-checksums).

```bash
for file in weights/soccer_yolo_unified.pt weights/pnlcalib/{SV_kp,SV_lines} \
            assets/smplx/SMPLX_NEUTRAL.npz assets/appearance/{smplx_pbr_mesh.bin,kit_template.png}
do
  test -s "$file" || echo "Missing or empty: $file"
done
```

If you already have authorized copies of RC3 packs 01–03, you can install them **instead of** the manual steps above. The installer checks the [archive hashes](configs/asset_checksums.txt) and extracts the files locally. It overwrites matching paths.

```bash
PACKS=/path/to/release_packages
python scripts/setup_assets.py --packages-dir "$PACKS" --only 01_ 02_ 03_
```

</details>

The [optional 2D pose model](docs/ASSETS.md#optional-2d-pose-model) is for pose comparison. A standard YOLO checkpoint cannot replace the Soccer4D joint model. [Training datasets](docs/DATASETS.md) are only needed for training or evaluation.

### 3. Reconstruct in Chat (recommended)

Open the cloned repository in Codex or Antigravity with a vision-capable agent that can run commands in the environment above. Replace the four placeholders and send this prompt. If the agent cannot find the workspace Skill, ask it to read [SKILL.md](.agents/skills/soccer-3d-reconstruction/SKILL.md) in the same workspace.

> Follow the `soccer-3d-reconstruction` Skill to reconstruct a 3D soccer scene from frame `<start>` through frame `<end>` of `<video or frame directory>` at `<fps>` fps. Compare the original footage, predicted skeletons and broadcast-camera renders window by window. Complete two rounds of visual review, save the reproducibility bundle and start a local web preview.

<details>
<summary>Chinese prompt</summary>

> 请按照 `soccer-3d-reconstruction` Skill 重建 `<视频或帧目录>` 第 `<起始帧>` 到 `<结束帧>` 帧（`<fps>` fps）的 3D 足球场景。逐窗对比原画、预测骨架与原机位渲染，完成两轮视觉复核，保存复现包并启动本地网页预览。

</details>

Frame ranges include both endpoints. Video indices start at 0. For an image sequence, use the frame IDs in the filenames. For example, frames 0–99 at 25 fps cover four seconds.

The agent plans segments of about 4.5 seconds with 1 second of overlap. Visual review then uses windows of up to 60 frames. Ball close-ups cover every frame. Full-frame comparison starts with up to eight frames per window and automatically adds frames for players whose brief appearances would otherwise be missed. The reviewer can request more detail. Review can end early if a round produces no changes. See `review_run.json` for the actual rounds and the [review protocol](.agents/skills/soccer-3d-reconstruction/visual-review.md) for the evidence format.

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

The Chat workflow starts a local preview. To reopen it, point the server at the reviewed `web/` directory reported by the agent. For the API example above, run the command below and open [localhost:8739](http://127.0.0.1:8739/).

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

## Replay a saved reconstruction

For the API video example, keep the frames extracted into `outputs/clip/raw_jsons/`. For image input, retain the original numbered files. The working directory can contain symbolic links to them. Preview images do not have the same checksums. After setup, point `--images-dir` at the matching source frames and choose unused paths for `outputs/replay/` and its sibling `outputs/replay_initial/`. The following command restores the saved fit without calling a vision model.

```bash
python scripts/visual_review.py \
  --review-bundle outputs/clip/review_bundle \
  --images-dir outputs/clip/raw_jsons \
  --work-dir outputs/replay
```

Open `outputs/replay/review_run.json`. Check that `different_files` is empty and that `checked_files` covers the expected exports. The [reproduction guide](docs/VISUAL_REVIEW.md) also covers refitting and updating a pitch.

## Run the demos locally

**Four plays from the project page.** The website repository contains the static viewer and its media. Clone it once, serve it over HTTP and open [localhost:8765](http://127.0.0.1:8765/). You only need Git, Python 3 and a WebGL2 browser.

```bash
git clone --depth 1 https://github.com/Soccer4D/soccer4d.github.io.git soccer4d-site
python -m http.server 8765 --bind 127.0.0.1 --directory soccer4d-site
```

**Optional six-scene gallery.** If you already have [RC3 pack 05](docs/ASSETS.md), stop the previous server with Ctrl+C. From the reconstruction repository root, run the commands below and open [the gallery](http://127.0.0.1:8765/).

```bash
PACKS=/path/to/release_packages
python scripts/setup_assets.py --packages-dir "$PACKS" --only 05_
python demo/serve.py 8765 --local
```

## Render a replay

WebGL, Blender Standard (`v1`) and Blender Cinematic (`raytrace`) use the same player motion, ball trajectory and cameras. Switching renderers requires no new reconstruction. To capture the WebGL replay, use the reviewed `web/` directory.

```bash
python scripts/render_webgl.py --web-dir outputs/clip/web --out-mp4 outputs/clip/replay.mp4
```

<details>
<summary>Render both Blender versions</summary>

Install Blender 4.2 and FFmpeg. This example uses GPU 0 and the [appearance upgrade](scripts/upgrade_appearance.py), which also needs the [face texture library](https://drive.google.com/drive/folders/1_9R3KKO8AdyLFUKFnuih1KCui8lvDXTH?usp=drive_link) placed under `assets/appearance/face_library/` (see [Player appearance](docs/ASSETS.md#player-appearance)). Download the World Cup boards and stands from the website repository below, grab the optional [Champions League board](https://drive.google.com/file/d/1eek-PKUuoXLkK7xG6z_CRKpiQntp6uou/view?usp=drive_link) (`assets/stadium/ucl_led_v21.png`), or [extract pack 04](docs/ASSETS.md#stadium-textures) if you already have it.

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

## Development and licensing

The [pipeline guide](docs/GUIDE.md) explains the stages and intermediate files. The implementation is under [`soccer_recon/`](soccer_recon/), command-line entry points are under [`scripts/`](scripts/) and regression tests are under [`tests/`](tests/). To run the tests in the environment above, use the following commands.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q -rs tests/
```

The original Soccer4D code is available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Section 2 excludes Anthropic and the other parties it defines. Other users may use the code commercially under the license terms. Earlier MIT grants remain in effect.

[Third-party components](third_party/README.md) retain their own licenses, including [PnLCalib](third_party/PnLCalib/LICENSE) and [ball3d](third_party/ball3d/LICENSE). Model weights, SMPL-X data, textures and broadcast footage have separate terms. Review the [distribution boundaries](docs/DATASETS.md#distribution-boundaries) before sharing assets or results.
