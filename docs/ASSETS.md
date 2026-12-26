# Model weights and media

Paths are relative to the repository root. Download model weights from the sources below. The base kit is included, and the player mesh is generated locally.

The four public interactive examples are available in the [website repository](https://github.com/Soccer4D/soccer4d.github.io) with their media and run without inference weights.

## Public download checklist

| Need | Asset | Public source | Local path |
| --- | --- | --- | --- |
| **Required** (reconstruction) | Unified detector, mesh & ball-height model | [soccer_yolo_unified.pt](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) | `weights/soccer_yolo_unified.pt` |
| **Required** (reconstruction) | Player mesh | [Build locally](#player-appearance) | `assets/appearance/smplx_pbr_mesh.bin` |
| **Included** (reconstruction) | Unbranded kit | [Base template](../web_template/kit_template.png) | `web_template/kit_template.png` |
| **Required** (reconstruction) | Single-view pitch calibration weights | [PnLCalib v1.0.0](https://github.com/mguti97/PnLCalib/releases/tag/v1.0.0) — [SV_kp](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp), [SV_lines](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines) | `weights/pnlcalib/SV_kp`, `weights/pnlcalib/SV_lines` |
| **Required** (reconstruction) | Neutral SMPL-X body model (NPZ) | [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php) (registration required) | `assets/smplx/SMPLX_NEUTRAL.npz` |
| **Recommended** (reconstruction) | Canonical mean pose & shape parameters | [OpenMMLab](https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz) | `assets/smpl_mean_params.npz` |
| **Optional** (Blender World Cup theme) | Lusail LED board & stadium stands | [Website repo](https://github.com/Soccer4D/soccer4d.github.io) (`curl` below) | `assets/stadium/lusail_led_v21.png`, `assets/stadium/wc2022_crowd_stands.png` |
| **Optional** (Blender UCL theme) | Champions League LED board | [ucl_led_v21.png](https://drive.google.com/file/d/1eek-PKUuoXLkK7xG6z_CRKpiQntp6uou/view?usp=drive_link) | `assets/stadium/ucl_led_v21.png` |
| **Optional** (2D pose comparison) | Ultralytics YOLO11l-pose | [Hugging Face](https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11l-pose.pt) | `weights/yolo11l-pose.pt` |

For step-by-step setup commands, see the [README download instructions](../README.md#2-download-the-reconstruction-assets) or the [Chinese version](../README.zh-CN.md#2-下载重建资源).

## Reconstruction files

- **Soccer4D model.** Download [soccer_yolo_unified.pt](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) to `weights/soccer_yolo_unified.pt`. It contains the detector, body mesh head and ball-height head.
- **Camera calibration.** Use [PnLCalib’s single-view weights](https://github.com/mguti97/PnLCalib#weights), [SV_kp](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp) and [SV_lines](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines). Keep both names unchanged in `weights/pnlcalib/`.
- **Body model.** Sign in to [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php), follow the provider’s terms and extract the neutral model to `assets/smplx/SMPLX_NEUTRAL.npz`. Choose the SMPL-X NPZ file. Renaming a PKL or SMPL file will not work.
- **Initialization.** Download [OpenMMLab’s mean parameters](https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz) to `assets/smpl_mean_params.npz` to match the reference setup. The [mesh head](../soccer_recon/perception/mesh_head.py) has fallback values if this file is absent.

## Player appearance

The default WebGL replay uses a clothed player built on your machine. Sign in to [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php), accept the applicable [model license](https://smpl-x.is.tue.mpg.de/modellicense.html) and save the neutral NPZ file as `assets/smplx/SMPLX_NEUTRAL.npz`. From the repository root, run the following command.

```bash
python scripts/build_player_mesh.py
```

[The builder](../scripts/build_player_mesh.py) maps the neutral body to the replay’s 22 animated joints and assigns separate material regions to the shirt, shorts, socks and boots. It writes `assets/appearance/smplx_pbr_mesh.bin` locally. Use `--force` only to replace a mesh you no longer need. Keep the model and generated meshes out of Git. Check the applicable terms before sharing exported assets.

### Customize a player

- **Team colors.** Set `shirt_rgb`, `stripe_rgb`, `shorts_rgb`, `socks_rgb` and `stripe_style` in the reconstruction plan’s `kits` entries. The [kit painter](../soccer_recon/reconstruction/stage_reconstruct.py) draws the front, back, sleeves, shorts and socks on the [1024 × 1024 template](../web_template/kit_template.png). For a custom base, keep the panel layout and save your file as `assets/appearance/kit_template.png`. The painter replaces the team-color panels during export.
- **Mesh and fabric.** Follow [the Blender preparation steps](BLENDER_RENDERING.md#prepare-the-blender-input) on a copy of the replay. The [appearance script](../soccer_recon/appearance/upgrade_appearance.py) refines the hands and clothing, builds a separate [UV atlas](../soccer_recon/appearance/uv_atlas_builder.py) and [draws kit details](../soccer_recon/appearance/kit_uv_1024.py). It verifies that the player animation, camera data and ball trajectory stay unchanged.
- **Optional references.** The upgrade uses generated textures by default. For portraits you have permission to use, pass `--face-lib-dir PATH` with 1024 × 1024 anatomical UV textures named `p1.jpg`, `p2.jpg` and so on. Each texture must match the atlas layout. For the `wc2022` away kit, `--reference-kit-dir PATH` accepts a front-and-back jersey sheet named `fra_2022_home_jersey.jpg`. Use `--no-broadcast-sample` to retain the player colors in the replay instead of sampling the video.

The website shows customized appearances. The default export uses generic faces and kits, so its appearance will differ.

## Optional 2D pose model

The [pose comparison tool](../soccer_recon/reconstruction/export_pose_compare.py) can use [Ultralytics YOLO11l-pose](https://huggingface.co/Ultralytics/YOLO11/blob/main/yolo11l-pose.pt). Skip this download for standard reconstruction.

```bash
mkdir -p weights
curl -fL https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11l-pose.pt \
  -o weights/yolo11l-pose.pt
```

## Stadium textures

For the World Cup theme, download the [Lusail LED board](https://raw.githubusercontent.com/Soccer4D/soccer4d.github.io/04c808c27ab393c046a55572ec3c8f552011aebf/assets/clips/stadium/lusail_led.png) and [stands](https://raw.githubusercontent.com/Soccer4D/soccer4d.github.io/04c808c27ab393c046a55572ec3c8f552011aebf/assets/clips/stadium/stands.png) from the website repository. Keep the local filenames shown below. The cinematic renderer reads the stands texture directly.

```bash
mkdir -p assets/stadium
STADIUM=https://raw.githubusercontent.com/Soccer4D/soccer4d.github.io/04c808c27ab393c046a55572ec3c8f552011aebf/assets/clips/stadium
curl -fL "$STADIUM/lusail_led.png" -o assets/stadium/lusail_led_v21.png
curl -fL "$STADIUM/stands.png" -o assets/stadium/wc2022_crowd_stands.png
```

For the Champions League theme (`ucl25`), download [ucl_led_v21.png](https://drive.google.com/file/d/1eek-PKUuoXLkK7xG6z_CRKpiQntp6uou/view?usp=drive_link) to `assets/stadium/ucl_led_v21.png`.

## File checksums

These SHA-256 values identify the standalone release files and the reference upstream files. Run `sha256sum` on the downloaded files to compare them. A provider may publish a different version later.

```text
9dec83d54716ac7b48ed6297e2ba4796581e41a709b904a06580017f59bb2cd2  weights/soccer_yolo_unified.pt
7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113  weights/pnlcalib/SV_kp
d72f4ed71734a2e3df9fa084f666e9b8adaef21bf69bac8952d6d3f970ff7455  weights/pnlcalib/SV_lines
376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992  assets/smplx/SMPLX_NEUTRAL.npz
3305081683ab20bdfacdd9d11b72a9fd91baf1884e468be2533bd74cdc270456  web_template/kit_template.png
6fd6dd687800da946d0a0492383f973b92ec20f166a0b829775882868c35fcdd  assets/smpl_mean_params.npz
61921abe1f2ed930bf28328a16b3162278cdb239a1e8280b6ac827119f13cee0  weights/yolo11l-pose.pt
52b80bff86685bebce383b89d69a00907e3bdee21f7d8cc00b18d9c25923c6da  assets/stadium/lusail_led_v21.png
eaf07f2202df4d8ef25daaa813023c48c079fc18e5dc819dfa5eff72c56d552c  assets/stadium/wc2022_crowd_stands.png
691290c2f8635723968159cf3d380c6faa27320587932fdcf8ea18e9a11e410d  assets/stadium/ucl_led_v21.png
```

## External Training Datasets (Not Bundled)

See [Dataset preparation](DATASETS.md) for the required layout, annotations and feature caches.

Training the unified detector/mesh head (`soccer_recon/perception/train.py`) uses public research datasets that must be downloaded from their official sources under their respective licenses:

- [WorldPose](https://eth-ait.github.io/WorldPoseDataset/): Monocular football 3D human pose & camera calibration dataset
- [SoccerNet-v3](https://www.soccer-net.org/data): Broadcast football detection and tracking
- [ISSIA-CNR Soccer](https://pspagnolo.jimdofree.com/download/): Multi-camera 3D ball trajectory benchmark (3D annotations & calibration via [SoccerNet-v3D v1.0.0](https://github.com/mguti97/SoccerNet-v3D/releases/tag/v1.0.0))
