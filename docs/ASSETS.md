# Model weights and media

For a new clip, start with the [download instructions](../README.md#2-download-the-reconstruction-assets) or the [Chinese version](../README.zh-CN.md#2-下载重建资源). File paths below are relative to the repository root. Project-owned release files are hosted in the [Soccer4D Google Drive folder](https://drive.google.com/drive/folders/1oxBWjVeRZTNkafQ44z5cCdevAW8G9NPA?usp=drive_link). The four public examples are available in the [website repository](https://github.com/Soccer4D/soccer4d.github.io) with their media. They run without inference weights.

## Reconstruction files

- **Soccer4D model.** Download [soccer_yolo_unified.pt](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) to `weights/soccer_yolo_unified.pt`. It contains the detector, body mesh head and ball-height head.
- **Camera calibration.** Use [PnLCalib’s single-view weights](https://github.com/mguti97/PnLCalib#weights), [SV_kp](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp) and [SV_lines](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines). Keep both names unchanged in `weights/pnlcalib/`.
- **Body model.** Sign in to [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php), follow the provider’s terms and extract the neutral model to `assets/smplx/SMPLX_NEUTRAL.npz`. Choose the SMPL-X NPZ file. Renaming a PKL or SMPL file will not work.
- **Initialization.** Download [OpenMMLab’s mean parameters](https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz) to `assets/smpl_mean_params.npz` to match the reference setup. The [mesh head](../soccer_recon/perception/mesh_head.py) has fallback values if this file is absent.

## Player appearance

The standard export reads [smplx_pbr_mesh.bin](https://drive.google.com/file/d/10jA_dFTBmqlo6VgycwQP1DBS0HVqmPUv/view?usp=drive_link) and [kit_template.png](https://drive.google.com/file/d/1a4WJgsNBesk9FXg3DwUNy4792HfnVgur/view?usp=drive_link) under `assets/appearance/`. The UV mesh in a finished website replay has a different layout.

The optional [appearance upgrade](../scripts/upgrade_appearance.py) also reads `assets/appearance/face_library/p*.jpg`, available from the [face_library Google Drive folder](https://drive.google.com/drive/folders/1_9R3KKO8AdyLFUKFnuih1KCui8lvDXTH?usp=drive_link) (or from pack 03 if you already have it). A fresh reconstruction does not require the face library.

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

For the original Champions League boards, download [ucl_led_v21.png](https://drive.google.com/file/d/1eek-PKUuoXLkK7xG6z_CRKpiQntp6uou/view?usp=drive_link) to `assets/stadium/ucl_led_v21.png`. If you already have all three textures in pack 04, install them together.

```bash
PACKS=/path/to/release_packages
python scripts/setup_assets.py --packages-dir "$PACKS" --only 04_
```

## File checksums

These SHA-256 values identify the standalone release files (and upstream files matching the RC3 reference setup). Run `sha256sum` on the downloaded files to compare them. A provider may publish a different version later.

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

*(Note: the earlier RC3 archive copy of `weights/soccer_yolo_unified.pt` has SHA-256 `db063a95e7ef7b66ead458525466005def81c26f8203b5bcbdaa10102162ecf0` because it included frozen SMPL-X buffers; both formats load identically using the local `assets/smplx/SMPLX_NEUTRAL.npz`.)*

## Release Package Manifest (v1.0.0-rc.3)

Use this inventory if you already have authorized copies of the archives. The setup script only verifies and unpacks local files. Pack 05 contains a separate six-scene gallery.

Total combined size: **1,200.15 MiB** (1.17 GiB).

| Package | Size | Files | Extracts To | SHA256 |
|---|---:|---:|---|---|
| `01_weights_perception_calib.tar.gz` | 842.75 MiB | 4 | `weights/` | `627270f5e8acbc8f9190c43fe915d99d9a89e041379fae4e4ccd77490f142ce8` |
| `02_weights_smplx_body.tar.gz` | 103.70 MiB | 2 | `assets/smplx/` & `assets/smpl_mean_params.npz` | `00dcba88bf5a8bbc0fca7f445a45113fcbf41ef4fb3a79d319a079b6ec1fd394` |
| `03_assets_player_appearance.tar.gz` | 13.57 MiB | 34 | `assets/appearance/` | `ee17f1d4510d341439faf403da010a7bcb25d8aa2ae601710285e7f150201ad0` |
| `04_assets_blender_stadium.tar.gz` | 1.13 MiB | 3 | `assets/stadium/` | `6eb2b24582459ec54a38896cdd88586031b5e01315e55bf7a5810e4782c930bf` |
| `05_demo_clips_bundle.tar.gz` | 239.01 MiB | 561 | `demo/assets/` | `6f8ef6392ce6180ac7a80264d326e1309b3654af27908989322d17471079ba51` |

### Package Contents

1. **`01_weights_perception_calib.tar.gz`**
   - `weights/soccer_yolo_unified.pt` — Unified detector + 3D SMPL-X mesh head + ball-height head
   - `weights/pnlcalib/SV_kp` & `weights/pnlcalib/SV_lines` — PnLCalib HRNetv2-W48 keypoint & line weights
   - `weights/yolo11l-pose.pt` — Optional 2D pose IK model
2. **`02_weights_smplx_body.tar.gz`**
   - `assets/smplx/SMPLX_NEUTRAL.npz` — Neutral SMPL-X body model *(users must comply with the official SMPL-X license)*
   - `assets/smpl_mean_params.npz` — Canonical mean pose parameters
3. **`03_assets_player_appearance.tar.gz`**
   - `assets/appearance/smplx_uv_mesh.bin`, `smplx_pbr_mesh.bin`, `smplx_pbr_mesh_orig.bin` — Canonical UV-mapped & relaxed-hand SMPL-X meshes
   - `assets/appearance/kit_template.png` — Base 1024 px kit UV layout
   - `assets/appearance/face_library/` (`p1.jpg`–`p25.jpg`) — 25 real-photo 1024 px UV facial textures
   - `assets/appearance/reference_kits/` — High-resolution reference kit sheets
4. **`04_assets_blender_stadium.tar.gz`**
   - `assets/stadium/lusail_led_v21.png` — 2022 World Cup Final LED perimeter board
   - `assets/stadium/ucl_led_v21.png` — UEFA Champions League LED perimeter board
   - `assets/stadium/wc2022_crowd_stands.png` — Multi-tier stadium crowd texture
5. **`05_demo_clips_bundle.tar.gz`**
   - Six match clips (`clip2_arg_goal`, `wc22_mbappe_volley`, `wc22_martinez_save`, `clip3_ucl_s0043`, `ucl_s0077_attack`, `ucl_s0074_counter`)
   - For each clip: `videos/{source.mp4, style3_webgl.mp4, style5_blender_v1.mp4, style6_blender_raytrace.mp4}` + `web3d/` interactive 3D WebGL2 assets
   - All six scenes also contain `reviewed/` and `videos/reviewed.mp4`. Use the six-scene archive matching the checksum above. RC3 also contains the four animated figures under `demo/assets/principles/`. Earlier packages have different hashes. In the distributed copy each review bundle path is relative to its audit folder. Only the matching review log digest in each lock changed. The original and published digests are recorded in `demo/assets/clips/audit/publication.json`. The audit directory includes the two review rounds, QA frames, browser checks, export metadata and motion digests.
   - `demo/assets/clips/stadium/{lusail_led.png, ucl_led.png, stands.png}` & `demo/assets/clips/thumbs/*.jpg`

## Verification & Extraction

```bash
# Verify SHA256 checksums only
python scripts/setup_assets.py --packages-dir /path/to/release_packages --verify-only

# Verify and extract all packages into the repository root
python scripts/setup_assets.py --packages-dir /path/to/release_packages

# Selectively extract only specific packages (e.g. Demo only, or Appearance + Blender)
python scripts/setup_assets.py --packages-dir /path/to/release_packages --only 05_
python scripts/setup_assets.py --packages-dir /path/to/release_packages --only 03_ 04_
```

## External Training Datasets (Not Bundled)

See [Dataset preparation](DATASETS.md) for the required layout, annotations and feature caches. The checked-in [release checksums](../configs/asset_checksums.txt) pin archive content even when local package names are reused.

Training the unified detector/mesh head (`soccer_recon/perception/train.py`) uses public research datasets that must be downloaded from their official sources under their respective licenses:

- [WorldPose](https://eth-ait.github.io/WorldPoseDataset/): Monocular football 3D human pose & camera calibration dataset
- [SoccerNet-v3](https://www.soccer-net.org/data): Broadcast football detection and tracking
- **ISSIA-CNR Soccer**: Multi-camera 3D ball trajectory benchmark
