<h1 align="center">Soccer4D</h1>
<p align="center"><strong>融合专项感知与视觉语言推理的单目足球比赛重建</strong></p>
<p align="center">
  <a href="https://soccer4d.github.io/">项目主页</a> ·
  <a href="https://soccer4d.github.io/#video">项目视频</a> ·
  <a href="https://soccer4d.github.io/#interactive-examples">交互演示</a> ·
  <a href="https://soccer4d.github.io/#abstract">论文摘要</a> ·
  <a href=".agents/skills/soccer-3d-reconstruction/SKILL.md">重建 Skill</a> ·
  <a href="README.md">English</a>
</p>

**Soccer4D 从单机位足球转播中重建随时间变化的三维场景。** 足球轨迹、球员位置和身体姿态都在同一个球场坐标系中。你可以在射门瞬间暂停，把视角转到射门球员身后，查看足球和触球脚的相对位置。切换视角时，原片和三维场景始终停在同一帧。

<p align="center">
  <a href="https://soccer4d.github.io/#video">
    <img width="100%" alt="点击观看 Soccer4D 1080p 4D 球场重建与同步回放演示视频" src="docs/media/di_maria_4d_cover_zh.jpg">
  </a>
</p>

**直接在浏览器里试试。** 打开[凌空抽射的第 114 帧](https://soccer4d.github.io/?scene=2&frame=114&camera=orig#interactive-examples)，逐帧查看触球过程，再拖动三维视角观察球员间距。你也可以查看[三维人体网格](https://soccer4d.github.io/#motion)，或拖动[球高曲线](https://soccer4d.github.io/#trajectory)，查看一次快速反击中的高空传球。支持 WebGL2 的浏览器可以直接体验全部四段演示，无需安装模型。

## 如何重建一次攻防

**球员到底有没有碰到球？** 在论文展示的 50 fps 片段中，球在第 062 帧离脚，到第 096 帧时与另一名球员的身体在画面中重叠。结合前后帧可以判断，这里没有发生触球。下一次触球是第 104 帧的左脚凌空抽射。这 0.84 秒对应一段连续飞行。如果在第 096 帧把球路拆开，就会凭空多出一次运动变化。

1. **标定相机。** 利用球场标线建立图像像素与场地位置的对应关系。短时间内缺少有效标定时，利用背景特征跟踪补齐。
2. **估计球员与足球的状态。** 共享网络检测画面中的人和球，估计球员的 SMPL-X 人体网格并预测球高。跟踪模块将各帧的观测连成轨迹。
3. **判断触球并求解运动。** 视觉语言模型（VLM）结合原画、局部特写和运动线索，判断触球与弹地时刻。系统对满足条件的飞行和滚动区间做物理拟合，再结合图像轨迹与球高估计求解完整球路，并用可信的触球位置修正击球腿姿态。
4. **渲染并复核。** 智能体对比转播原画、投影骨架和原机位 WebGL 渲染，重新检查有歧义的触球、遮挡和球员身份变化，再从另一视角核对修正后的动作。

即使原机位画面高度吻合，纵深仍可能有误。相机俯角较小时，球高的一点偏差就可能使估计位置偏移数米。用导出的轨迹做分析前，请检查遮挡区间和深度告警。

## 选择使用方式

| 目标 | 需要准备 |
| --- | --- |
| [在线体验四段比赛](https://soccer4d.github.io/#interactive-examples) | 支持 WebGL2 的浏览器，无需安装或 API 密钥。 |
| [重建自己的视频](#重建自己的视频) | [三个项目文件和上游模型](#2-下载重建资源)，以及支持看图的智能体或模型 API。 |
| [复现已保存的重建结果](#复现已保存的重建结果) | 复现包及其对应的原始帧，无需重新调用模型。 |
| [在本地运行演示](#在本地运行演示) | 在线四段请使用[网站仓库](https://github.com/Soccer4D/soccer4d.github.io)，另一套六段本地样例使用 05 包。 |

## 重建自己的视频

选择一段球场标线清晰、没有切换机位的连续镜头。第一次建议截取传球或射门前后的几秒，保留原始帧率，每次使用新的输出目录。

### 1. 安装运行环境

示例使用 Linux、Bash 和 Python 3.10。克隆后，后续命令均在仓库根目录运行。推理默认使用 `cuda:0`。请选用与显卡和驱动兼容的 PyTorch 和 torchvision。视觉复核需要支持 WebGL2 的 Chromium，导出视频还需要 FFmpeg。

```bash
git clone https://github.com/Soccer4D/Soccer4D.git
cd Soccer4D
conda create -n soccer4d python=3.10 -y
conda activate soccer4d
python -m pip install -e ".[review]"
python -m playwright install chromium
```

### 2. 下载重建资源

**下载以下三个 Soccer4D 项目文件。** 所有项目发布素材均托管在 [Soccer4D Google Drive 目录](https://drive.google.com/drive/folders/1oxBWjVeRZTNkafQ44z5cCdevAW8G9NPA?usp=drive_link)。重建新视频需要下表中的三个文件。只想体验效果，可以[直接看四段演示](https://soccer4d.github.io/#interactive-examples)或[在本地运行](#在本地运行演示)，无需下载模型。

| Soccer4D 文件 | 放置路径（相对仓库根目录） |
| --- | --- |
| [soccer_yolo_unified.pt](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) — 检测、人体网格和球高联合模型 | `weights/soccer_yolo_unified.pt` |
| [smplx_pbr_mesh.bin](https://drive.google.com/file/d/10jA_dFTBmqlo6VgycwQP1DBS0HVqmPUv/view?usp=drive_link) — 球员 PBR 网格 | `assets/appearance/smplx_pbr_mesh.bin` |
| [kit_template.png](https://drive.google.com/file/d/1a4WJgsNBesk9FXg3DwUNy4792HfnVgur/view?usp=drive_link) — 基础球衣模板 | `assets/appearance/kit_template.png` |

先创建目录，再按上表放入文件。

```bash
mkdir -p weights assets/appearance
```

**其余资源从官方渠道获取。** 下方命令可直接下载两份单机位标定权重和建议使用的平均参数。SMPL-X 人体模型需要单独登录官网下载。

| 来源 | 下载内容 | 放置位置 |
| --- | --- | --- |
| [PnLCalib](https://github.com/mguti97/PnLCalib#weights) | [SV_kp](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp) 和 [SV_lines](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines) | `weights/pnlcalib/` |
| [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php) | 注册登录并按授权条款下载，解压后取中性人体的 **NPZ** 文件 | `assets/smplx/SMPLX_NEUTRAL.npz` |
| [OpenMMLab](https://github.com/open-mmlab/mmhuman3d/blob/main/docs/getting_started.md) | [平均姿态与体形参数](https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz)（建议下载） | `assets/smpl_mean_params.npz` |

```bash
mkdir -p weights/pnlcalib assets/smplx
PNL=https://github.com/mguti97/PnLCalib/releases/download/v1.0.0
curl -fL "$PNL/SV_kp" -o weights/pnlcalib/SV_kp
curl -fL "$PNL/SV_lines" -o weights/pnlcalib/SV_lines
curl -fL https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz \
  -o assets/smpl_mean_params.npz
```

<details>
<summary>检查六个必需文件，或使用已有的 RC3 资源包</summary>

在仓库根目录运行以下命令，只会列出缺失或为空的文件。要核对具体版本，请比对[单文件 SHA-256 校验值](docs/ASSETS.md#file-checksums)。

```bash
for file in weights/soccer_yolo_unified.pt weights/pnlcalib/{SV_kp,SV_lines} \
            assets/smplx/SMPLX_NEUTRAL.npz assets/appearance/{smplx_pbr_mesh.bin,kit_template.png}
do
  test -s "$file" || echo "Missing or empty: $file"
done
```

如果已按授权取得 RC3 的 01、02、03 包，可以跳过上面的手动下载与放置步骤，直接执行下方命令。脚本会核对[压缩包校验值](configs/asset_checksums.txt)并在本地解压，覆盖同名文件。

```bash
PACKS=/path/to/release_packages
python scripts/setup_assets.py --packages-dir "$PACKS" --only 01_ 02_ 03_
```

</details>

[可选的 2D 姿态模型](docs/ASSETS.md#optional-2d-pose-model)用于姿态对比。通用 YOLO 权重无法替代 Soccer4D 联合模型。只有训练或评测时才需要准备[训练数据集](docs/DATASETS.md)。

### 3. 在 Chat 中重建（推荐）

在 Codex 或 Antigravity 中打开克隆好的仓库，选择能看图并在上述环境里执行命令的智能体。替换下面四个占位符后，在对话中发送这段话。如果智能体没有找到工作区 Skill，可以让它直接读取 [SKILL.md](.agents/skills/soccer-3d-reconstruction/SKILL.md)。

> 请按照 `soccer-3d-reconstruction` Skill 重建 `<视频或帧目录>` 第 `<起始帧>` 到 `<结束帧>` 帧（`<fps>` fps）的 3D 足球场景。逐窗对比原画、预测骨架与原机位渲染，完成两轮视觉复核，保存复现包并启动本地网页预览。

起止帧都包含在内。视频从第 0 帧计数。使用图片目录时，请填写文件名里的帧号。例如，25 fps 视频的第 0–99 帧一共是 4 秒。

智能体先按约 4.5 秒一段规划，相邻片段重叠 1 秒。视觉复核另按每窗最多 60 帧进行。球的局部特写覆盖每一帧。全幅对比每窗先选最多 8 帧，若漏掉短暂出现的球员，系统会自动补帧。复核时也可以要求补看细节。若一轮没有改动，复核可能提前结束。实际轮数以 `review_run.json` 为准，证据格式见[复核说明](.agents/skills/soccer-3d-reconstruction/visual-review.md)。

<details>
<summary>也可以通过视觉模型 API 运行</summary>

首次运行时复制配置文件。在 `example` 配置项下填写模型和服务地址，通过环境变量提供 `OPENAI_API_KEY`。这条路径会向配置的服务商发送图像，可能产生费用。请使用获准共享的素材。

```bash
cp -n configs/vlm_api_config.example.yaml configs/vlm_api_config.yaml
```

配置完成后，下面这条命令会处理一段 25 fps 视频的前 100 帧。若输入为编号图片，请把 `--video /path/to/clip.mp4` 换成 `--images-dir /path/to/frames`，并相应修改起止帧号。

```bash
python scripts/api_reconstruct.py \
  --config configs/vlm_api_config.yaml --model-name example \
  --video /path/to/clip.mp4 --frame-start 0 --frame-end 99 --fps 25 \
  --work-dir outputs/clip --visual-review \
  --review-window 60 --review-rounds 2 --review-steps 260
```

初版存放在 `outputs/clip/initial/`，复核后的网页在 `outputs/clip/web/`。若复核中断，可保留原工作目录与复核设置，移除原始输入和帧参数，改用 `--review-base outputs/clip/initial` 继续。调用统计见 `api_usage.json`。

</details>

### 4. 检查重建结果

Chat 流程会启动本地预览。重新打开时，将服务目录指向智能体给出的复核版 `web/` 目录。上面的 API 示例可以执行以下命令，然后打开[本机预览](http://127.0.0.1:8739/)。

```bash
python -m http.server 8739 --bind 127.0.0.1 --directory outputs/clip/web
```

| 复核输出目录中的文件 | 检查内容 |
| --- | --- |
| `web/` 和 `qa/` | 对照原片检查帧号和时序，重点查看脚与球的接触、遮挡和分段边界处的球员身份。 |
| `reconstruct_summary.json` 和 `review_run.json` | 检查深度告警、重投影误差中位数及其观测数，以及每轮复核的改动。 |
| `web/tracks.csv` 和 `web/camera.json` | 足球状态分为可见 `visible`、估计 `estimated` 和画外 `offscreen`。球员的地面位置标记为 `ground_estimate`。相机文件包含逐帧参数。 |
| `web/scene.glb` | 用 glTF 查看器打开动画。导出相机采用针孔模型。 |
| `review_bundle/` | 复现时需要用到，请连同原始帧和代码版本一起保留。 |

## 复现已保存的重建结果

对于上面的 API 视频示例，请保留 `outputs/clip/raw_jsons/` 中提取的源帧。对于图片输入，请保留带编号的原始文件，工作目录里可能只有指向它们的符号链接。压缩过的网页预览图无法通过原帧校验。环境装好后，将 `--images-dir` 指向对应的源帧目录，确保 `outputs/replay/` 和同级的 `outputs/replay_initial/` 均未被占用。以下命令直接恢复已保存的拟合结果，无需调用视觉模型。

```bash
python scripts/visual_review.py \
  --review-bundle outputs/clip/review_bundle \
  --images-dir outputs/clip/raw_jsons \
  --work-dir outputs/replay
```

查看 `outputs/replay/review_run.json`，确认 `different_files` 为空，且 `checked_files` 覆盖了预期的导出文件。重新拟合和更新球场的方法见[复现指南](docs/VISUAL_REVIEW.md)。

## 在本地运行演示

**项目主页的四段比赛。** 网站仓库包含静态页面和演示素材。克隆后通过 HTTP 启动，打开[本机网页](http://127.0.0.1:8765/)。只需 Git、Python 3 和支持 WebGL2 的浏览器。

```bash
git clone --depth 1 https://github.com/Soccer4D/soccer4d.github.io.git soccer4d-site
python -m http.server 8765 --bind 127.0.0.1 --directory soccer4d-site
```

**另有六段本地样例（可选）。** 如果你已有 [RC3 的 05 包](docs/ASSETS.md)，用 Ctrl+C 停止前一个服务，回到重建仓库根目录执行以下命令，再打开[本地样例库](http://127.0.0.1:8765/)。

```bash
PACKS=/path/to/release_packages
python scripts/setup_assets.py --packages-dir "$PACKS" --only 05_
python demo/serve.py 8765 --local
```

## 渲染回放

WebGL、Blender 标准（`v1`）和 Blender 电影风格（`raytrace`）共用球员动作、足球轨迹和相机数据。切换渲染方式无需重新重建。录制 WebGL 回放时，请使用复核后的 `web/` 目录。

```bash
python scripts/render_webgl.py --web-dir outputs/clip/web --out-mp4 outputs/clip/replay.mp4
```

<details>
<summary>渲染两个 Blender 版本</summary>

安装 Blender 4.2 和 FFmpeg。下例使用 0 号 GPU，并通过[外观升级脚本](scripts/upgrade_appearance.py)准备球员贴图，需下载[人脸贴图库](https://drive.google.com/drive/folders/1_9R3KKO8AdyLFUKFnuih1KCui8lvDXTH?usp=drive_link)放到 `assets/appearance/face_library/`（详见[球员外观说明](docs/ASSETS.md#player-appearance)）。世界杯主题的广告牌和看台可直接从官网仓库下载；欧冠主题广告牌可单独下载 [ucl_led_v21.png](https://drive.google.com/file/d/1eek-PKUuoXLkK7xG6z_CRKpiQntp6uou/view?usp=drive_link) 放到 `assets/stadium/ucl_led_v21.png`。如果已有 04 包，也可按[球场素材说明](docs/ASSETS.md#stadium-textures)直接解压。

```bash
mkdir -p assets/stadium
STADIUM=https://raw.githubusercontent.com/Soccer4D/soccer4d.github.io/04c808c27ab393c046a55572ec3c8f552011aebf/assets/clips/stadium
curl -fL "$STADIUM/lusail_led.png" -o assets/stadium/lusail_led_v21.png
curl -fL "$STADIUM/stands.png" -o assets/stadium/wc2022_crowd_stands.png
```

将 `BLENDER_BIN` 设为 Blender 的可执行文件路径。复制一份复核结果用于渲染，以保留原始输出。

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

球场主题、相机选项及多 GPU 渲染见[渲染指南](docs/BLENDER_RENDERING.md)。

</details>

## 开发与许可

[流程指南](docs/GUIDE.md)介绍了各阶段和中间文件。[`soccer_recon/`](soccer_recon/) 存放核心实现，[`scripts/`](scripts/) 提供命令行入口，[`tests/`](tests/) 包含回归测试。在前面创建的环境中运行以下命令即可测试。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q -rs tests/
```

Soccer4D 原创代码采用 [MIT + NO CLAUDE 许可证（MITNC-1.0）](LICENSE)。第 2 条将 Anthropic 及该条款界定的其他主体排除在授权范围之外。其他用户可在遵守许可条款的前提下商用。此前已授予的 MIT 许可仍然有效。

[第三方组件](third_party/README.md)按各自的许可证使用，包括 [PnLCalib](third_party/PnLCalib/LICENSE) 和 [ball3d](third_party/ball3d/LICENSE)。模型权重、SMPL-X 数据、贴图和转播画面有各自的使用条款。分发素材或结果前，请查阅[分发范围说明](docs/DATASETS.md#distribution-boundaries)。
