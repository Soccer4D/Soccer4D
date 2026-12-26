# Model weights and media

All assets needed to reconstruct new clips and render WebGL/Blender replays are available from public sources below. File paths are relative to the repository root. Project-owned release files are hosted in the [Soccer4D Google Drive folder](https://drive.google.com/drive/folders/1oxBWjVeRZTNkafQ44z5cCdevAW8G9NPA?usp=drive_link), while third-party models come from their official upstream releases.

The four public interactive examples are available in the [website repository](https://github.com/Soccer4D/soccer4d.github.io) with their media and run without inference weights.

## Public download checklist

| Need | Asset | Public source | Local path |
| --- | --- | --- | --- |
| **Required** (reconstruction) | Unified detector, mesh & ball-height model | Google Drive (`required/`) — [soccer_yolo_unified.pt](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) | `weights/soccer_yolo_unified.pt` |
| **Required** (reconstruction) | Player PBR mesh | Google Drive (`required/`) — [smplx_pbr_mesh.bin](https://drive.google.com/file/d/10jA_dFTBmqlo6VgycwQP1DBS0HVqmPUv/view?usp=drive_link) | `assets/appearance/smplx_pbr_mesh.bin` |
| **Required** (reconstruction) | Base player kit template | Google Drive (`required/`) — [kit_template.png](https://drive.google.com/file/d/1a4WJgsNBesk9FXg3DwUNy4792HfnVgur/view?usp=drive_link) | `assets/appearance/kit_template.png` |
| **Required** (reconstruction) | Single-view pitch calibration weights | [PnLCalib v1.0.0](https://github.com/mguti97/PnLCalib/releases/tag/v1.0.0) — [SV_kp](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp), [SV_lines](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines) | `weights/pnlcalib/SV_kp`, `weights/pnlcalib/SV_lines` |
| **Required** (reconstruction) | Neutral SMPL-X body model (NPZ) | [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php) (registration required) | `assets/smplx/SMPLX_NEUTRAL.npz` |
| **Recommended** (reconstruction) | Canonical mean pose & shape parameters | [OpenMMLab](https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz) | `assets/smpl_mean_params.npz` |
| **Optional** (Blender appearance) | Real-photo UV face library (`p1.jpg`–`p25.jpg`) | Google Drive (`optional_blender/`) — [face_library/](https://drive.google.com/drive/folders/1_9R3KKO8AdyLFUKFnuih1KCui8lvDXTH?usp=drive_link) | `assets/appearance/face_library/` |
| **Optional** (Blender World Cup theme) | Lusail LED board & stadium stands | [Website repo](https://github.com/Soccer4D/soccer4d.github.io) (`curl` below) | `assets/stadium/lusail_led_v21.png`, `assets/stadium/wc2022_crowd_stands.png` |
| **Optional** (Blender UCL theme) | Champions League LED board | Google Drive (`optional_blender/`) — [ucl_led_v21.png](https://drive.google.com/file/d/1eek-PKUuoXLkK7xG6z_CRKpiQntp6uou/view?usp=drive_link) | `assets/stadium/ucl_led_v21.png` |
| **Optional** (2D pose comparison) | Ultralytics YOLO11l-pose | [Hugging Face](https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11l-pose.pt) | `weights/yolo11l-pose.pt` |

For step-by-step setup commands, see the [README download instructions](../README.md#2-download-the-reconstruction-assets) or the [Chinese version](../README.zh-CN.md#2-下载重建资源).

## Reconstruction files

- **Soccer4D model.** Download [soccer_yolo_unified.pt](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) to `weights/soccer_yolo_unified.pt`. It contains the detector, body mesh head and ball-height head.
- **Camera calibration.** Use [PnLCalib’s single-view weights](https://github.com/mguti97/PnLCalib#weights), [SV_kp](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp) and [SV_lines](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines). Keep both names unchanged in `weights/pnlcalib/`.
- **Body model.** Sign in to [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php), follow the provider’s terms and extract the neutral model to `assets/smplx/SMPLX_NEUTRAL.npz`. Choose the SMPL-X NPZ file. Renaming a PKL or SMPL file will not work.
- **Initialization.** Download [OpenMMLab’s mean parameters](https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz) to `assets/smpl_mean_params.npz` to match the reference setup. The [mesh head](../soccer_recon/perception/mesh_head.py) has fallback values if this file is absent.

## Player appearance

The standard export reads [smplx_pbr_mesh.bin](https://drive.google.com/file/d/10jA_dFTBmqlo6VgycwQP1DBS0HVqmPUv/view?usp=drive_link) and [kit_template.png](https://drive.google.com/file/d/1a4WJgsNBesk9FXg3DwUNy4792HfnVgur/view?usp=drive_link) under `assets/appearance/`. The UV mesh in a finished website replay has a different layout.

The optional [appearance upgrade](../scripts/upgrade_appearance.py) also reads `assets/appearance/face_library/p*.jpg`, available from the [face_library Google Drive folder](https://drive.google.com/drive/folders/1_9R3KKO8AdyLFUKFnuih1KCui8lvDXTH?usp=drive_link). It builds `smplx_uv_mesh.bin` automatically from `assets/appearance/smplx_pbr_mesh.bin` and `assets/smplx/SMPLX_NEUTRAL.npz`, so no separate UV mesh download is required. A fresh reconstruction does not require the face library.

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
a47c81b03904db89ba95ce995df389bfe3aab4a1a1758976fac2c53ae6348030  assets/appearance/smplx_pbr_mesh.bin
ed5abca400c4a75bc73f6ce910cb9baf2872ab3d97787375a4e566612f364c43  assets/appearance/kit_template.png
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
- **ISSIA-CNR Soccer**: Multi-camera 3D ball trajectory benchmark
