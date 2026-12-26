<h1 align="center"><img src="demo/mark.svg" alt="" width="32" height="32" align="absmiddle"> &nbsp;Soccer4D</h1>
<p align="center"><strong>融合专项感知与视觉语言推理的单目足球比赛重建</strong></p>
<p align="center">
  <a href="https://soccer4d.github.io/"><img src="docs/media/site-zh.svg" alt="项目主页" height="32" width="108" align="middle"></a>
  <a href="https://soccer4d.github.io/paper/Soccer4D.pdf"><img src="docs/media/paper-zh.svg" alt="论文 PDF" height="32" width="108" align="middle"></a>
  <a href="https://soccer4d.github.io/#interactive-examples"><img src="docs/media/play-zh.svg" alt="交互演示" height="32" width="108" align="middle"></a>
  <a href="https://soccer4d.github.io/#video"><img src="docs/media/video-zh.svg" alt="项目视频" height="32" width="108" align="middle"></a>
  <a href="https://soccer4d.github.io/#abstract"><img src="docs/media/summary-zh.svg" alt="论文摘要" height="32" width="108" align="middle"></a>
  &nbsp; <a href="README.md">English</a>
</p>

**Soccer4D 将单机位足球转播重建为可自由切换视角的三维回放。** 在射门瞬间暂停，把镜头转到球员身后，就能看清足球与触球脚的相对位置。换个角度看，球路、球员位置和身体姿态依然与原片逐帧同步。

<p align="center">
  <a href="https://soccer4d.github.io/#video">
    <img width="100%" alt="点击观看 Soccer4D 1080p 4D 球场重建与同步回放演示视频" src="docs/media/di_maria_4d_cover_zh.jpg">
  </a>
</p>

<p align="center"><a href="#快速开始">快速开始</a> &nbsp;·&nbsp; <a href="#渲染回放">渲染回放</a> &nbsp;·&nbsp; <a href="#-基准评测">基准评测</a> &nbsp;·&nbsp; <a href="#使用文档">使用文档</a></p>

## 快速开始

从自己的比赛视频中选取一次传球或射门，重建几秒钟的三维回放。请选用球场标线清晰、没有切换机位的连续镜头。

开始前，请先确认能获取[三项项目文件](#2-下载重建资源)，并在 [SMPL-X 官网](https://smpl-x.is.tue.mpg.de/download.php)注册账号。

### 1. 安装运行环境

以下配置已在 Linux x86-64、Python 3.10 和支持 CUDA 12.1 的 NVIDIA 驱动上验证。请先安装 Git、Conda 和 curl，在 Bash 中运行以下命令。其他显卡或驱动请按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/)选择匹配的版本。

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

后续命令均在仓库根目录运行。推理默认使用 `cuda:0`，视觉复核需要支持 WebGL2 的 Chromium。导出 MP4 还需安装带 `libx264` 的 FFmpeg。

### 2. 下载重建资源

**下载以下三个 Soccer4D 项目文件。** 所有项目发布素材均托管在 [Soccer4D Google Drive 目录](https://drive.google.com/drive/folders/1oxBWjVeRZTNkafQ44z5cCdevAW8G9NPA?usp=drive_link)（以下三个必需文件位于 `required/` 子目录中）。先创建目标目录，再将下表中的三个文件下载并放到对应路径。

```bash
mkdir -p weights assets/appearance
```

| Soccer4D 文件 | 放置路径（相对仓库根目录） |
| --- | --- |
| [soccer_yolo_unified.pt](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) — 检测、人体网格和球高联合模型 | `weights/soccer_yolo_unified.pt` |
| [smplx_pbr_mesh.bin](https://drive.google.com/file/d/10jA_dFTBmqlo6VgycwQP1DBS0HVqmPUv/view?usp=drive_link) — 球员 PBR 网格 | `assets/appearance/smplx_pbr_mesh.bin` |
| [kit_template.png](https://drive.google.com/file/d/1a4WJgsNBesk9FXg3DwUNy4792HfnVgur/view?usp=drive_link) — 基础球衣模板 | `assets/appearance/kit_template.png` |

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
<summary>检查六个必需文件</summary>

在仓库根目录运行以下命令，只会列出缺失或为空的文件。要核对具体版本，请比对 [SHA-256 校验值](docs/ASSETS.md#file-checksums)。

```bash
for file in weights/soccer_yolo_unified.pt weights/pnlcalib/{SV_kp,SV_lines} \
            assets/smplx/SMPLX_NEUTRAL.npz assets/appearance/{smplx_pbr_mesh.bin,kit_template.png}
do
  test -s "$file" || echo "Missing or empty: $file"
done
```

</details>

完整的公开资源下载清单见 [docs/ASSETS.md](docs/ASSETS.md#public-download-checklist)，其中也包含可选的 [Blender 渲染素材](#渲染回放)（`face_library/` 与球场贴图）以及用于姿态对比的[可选 2D 姿态模型](docs/ASSETS.md#optional-2d-pose-model)。通用 YOLO 权重无法替代 Soccer4D 联合模型。只有训练或评测时才需要准备[训练数据集](docs/DATASETS.md)。

### 3. 在 Chat 中重建（推荐）

打开项目仓库，选择能查看图像并执行命令的智能体。填入视频路径、起始帧、结束帧和原始帧率后，发送以下提示词。

> 请按照 `soccer-3d-reconstruction` Skill 重建 `<视频或帧目录>` 第 `<起始帧>` 到 `<结束帧>` 帧（`<fps>` fps）的 3D 足球场景。逐窗对比原画、预测骨架与原机位渲染，完成两轮视觉复核，保存复现包并启动本地网页预览。

起止帧都包含在内。视频从第 0 帧计数。使用图片目录时，请填写文件名里的帧号。例如，25 fps 视频的第 0–99 帧一共是 4 秒。

如果智能体没有自动找到 Skill，可以让它读取当前仓库的 [SKILL.md](.agents/skills/soccer-3d-reconstruction/SKILL.md)。

<details>
<summary>智能体如何逐窗复核</summary>

智能体先按约 4.5 秒一段规划，相邻片段重叠 1 秒。视觉复核另按每窗最多 60 帧进行。球的局部特写覆盖每一帧。全幅对比每窗先选最多 8 帧，若漏掉短暂出现的球员，系统会自动补帧。复核时也可以要求补看细节。若一轮没有改动，复核可能提前结束。实际轮数以 `review_run.json` 为准，证据格式见[复核说明](.agents/skills/soccer-3d-reconstruction/visual-review.md)。

</details>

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

重建完成后，智能体会打开预览。对照原片与渲染画面，旋转视角检查脚与球的接触位置。

<details>
<summary>重新打开回放并检查导出文件</summary>

重新打开时，将服务目录指向智能体给出的复核版 `web/` 目录。上面的 API 示例可以执行以下命令，然后打开[本机预览](http://127.0.0.1:8739/)。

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

</details>

## 渲染回放

WebGL、Blender 标准（`v1`）和 Blender 电影风格（`raytrace`）共用球员动作、足球轨迹和相机数据。切换渲染方式无需重新重建。录制 WebGL 回放时，请使用复核后的 `web/` 目录。

```bash
python scripts/render_webgl.py --web-dir outputs/clip/web --out-mp4 outputs/clip/replay.mp4
```

<details>
<summary>渲染两个 Blender 版本</summary>

安装 Blender 4.2 和 FFmpeg。下例使用 0 号 GPU，并通过[外观升级脚本](scripts/upgrade_appearance.py)准备球员贴图，需要另备 [03 包中的人脸贴图库](docs/ASSETS.md#player-appearance)（**外部下载链接待补充**）。世界杯主题的广告牌和看台可直接从官网仓库下载。如果已有 04 包，可按[球场素材说明](docs/ASSETS.md#stadium-textures)解压，跳过这两次下载。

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

## 📊 基准评测

检测结果按 AP / AR（%）排列。**粗体**表示单项最优，含并列结果。破折号（—）表示未报告。

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">模型</th>
      <th colspan="2">⚽ 足球检测<br>AP<sub>50</sub> / AR<sub>50</sub>@3 ↑</th>
      <th colspan="3">🏃 人员检测<br>AP<sub>50</sub> / AR<sub>50</sub>@100 ↑</th>
      <th rowspan="2">FPS&nbsp;↑</th>
    </tr>
    <tr><th nowrap>SoccerNet-v3D</th><th nowrap>GSR-2025</th><th nowrap>SoccerNet-v3</th><th nowrap>WorldPose</th><th nowrap>GSR-2025</th></tr>
  </thead>
  <tbody>
    <tr><th colspan="7" align="left">通用检测模型 · COCO 零样本</th></tr>
    <tr><td align="left" nowrap>YOLOv8x</td><td align="center">22.2&#8239;/&#8239;44.7</td><td align="center">29.2&#8239;/&#8239;48.4</td><td align="center">87.6&#8239;/&#8239;94.7</td><td align="center">94.1&#8239;/&#8239;97.6</td><td align="center">89.3&#8239;/&#8239;93.9</td><td align="center">83.8</td></tr>
    <tr><td align="left" nowrap>YOLO11x</td><td align="center">17.5&#8239;/&#8239;42.5</td><td align="center">31.0&#8239;/&#8239;49.3</td><td align="center">86.7&#8239;/&#8239;94.9</td><td align="center">93.8&#8239;/&#8239;97.8</td><td align="center">89.8&#8239;/&#8239;94.4</td><td align="center">82.8</td></tr>
    <tr><td align="left" nowrap>YOLO26x</td><td align="center">34.8&#8239;/&#8239;53.4</td><td align="center">35.1&#8239;/&#8239;52.7</td><td align="center">86.0&#8239;/&#8239;94.9</td><td align="center">94.3&#8239;/&#8239;97.9</td><td align="center">90.3&#8239;/&#8239;<strong>94.5</strong></td><td align="center">89.6</td></tr>
    <tr><td align="left" nowrap>RT-DETR-X</td><td align="center">31.2&#8239;/&#8239;45.1</td><td align="center">22.7&#8239;/&#8239;40.7</td><td align="center">87.8&#8239;/&#8239;<strong>96.0</strong></td><td align="center">92.0&#8239;/&#8239;96.5</td><td align="center">87.5&#8239;/&#8239;92.4</td><td align="center"><strong>178.4</strong></td></tr>
    <tr><th colspan="7" align="left">足球专项模型</th></tr>
    <tr><td align="left" nowrap>YOLO-SN-Ball</td><td align="center">59.2&#8239;/&#8239;70.5</td><td align="center">36.5&#8239;/&#8239;53.6</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">119.2</td></tr>
    <tr><td align="left" nowrap>YOLO-SN-Ball-Opt</td><td align="center"><strong>83.7</strong>&#8239;/&#8239;<strong>90.9</strong></td><td align="center"><strong>38.8</strong>&#8239;/&#8239;56.2</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">116.9</td></tr>
    <tr><td align="left" nowrap>SoccerMaster</td><td align="center">—</td><td align="center">—</td><td align="center">78.9&#8239;/&#8239;87.2</td><td align="center">93.5&#8239;/&#8239;97.8</td><td align="center"><strong>92.2</strong>&#8239;/&#8239;94.2</td><td align="center">36.2</td></tr>
    <tr><th colspan="7" align="left">统一感知模型</th></tr>
    <tr><td align="left" nowrap><strong>Soccer4D</strong></td><td align="center">68.5&#8239;/&#8239;83.6</td><td align="center">31.8&#8239;/&#8239;<strong>56.7</strong></td><td align="center"><strong>94.0</strong>&#8239;/&#8239;<strong>96.0</strong></td><td align="center"><strong>96.7</strong>&#8239;/&#8239;<strong>98.6</strong></td><td align="center">90.5&#8239;/&#8239;93.7</td><td align="center">64.0</td></tr>
  </tbody>
</table>

推理速度在单张 NVIDIA A800 上测得，各模型的输入分辨率不同（表 2）。

<details>
<summary><strong>三维球员网格 · WorldPose</strong></summary>

<table>
  <thead><tr><th align="left">方法</th><th>覆盖率 (%) ↑</th><th>MPJPE (mm) ↓</th><th>PVE (mm) ↓</th><th>骨盆位置误差 (m) ↓</th></tr></thead>
  <tbody>
    <tr><td align="left" nowrap>HMR&nbsp;2.0</td><td align="center"><strong>99.3</strong></td><td align="center">79.2</td><td align="center">—</td><td align="center">3.67</td></tr>
    <tr><td align="left" nowrap>SMPLer-X-B32</td><td align="center"><strong>99.3</strong></td><td align="center">79.9</td><td align="center">98.2</td><td align="center">4.05</td></tr>
    <tr><td align="left" nowrap>SAT-HMR</td><td align="center">79.0</td><td align="center">120.3</td><td align="center">—</td><td align="center">6.11</td></tr>
    <tr><td align="left" nowrap><strong>Soccer4D</strong></td><td align="center">99.2</td><td align="center"><strong>38.9</strong></td><td align="center"><strong>44.2</strong></td><td align="center"><strong>1.44</strong></td></tr>
  </tbody>
</table>

评测使用 WorldPose 完整测试集，共 13,141 帧。四种方法中，只有 Soccer4D 使用了 WorldPose 标注训练（表 3）。

</details>

<details>
<summary><strong>足球高度 · Dual-View Broadcast</strong></summary>

<table>
  <thead><tr><th align="left">方法</th><th>总体 MAE (m) ↓</th><th>低球 MAE (m) ↓</th><th>高球 MAE (m) ↓</th></tr></thead>
  <tbody>
    <tr><td align="left" nowrap>固定球高&nbsp;0.11&nbsp;m</td><td align="center">0.385</td><td align="center"><strong>0.093</strong></td><td align="center">1.562</td></tr>
    <tr><td align="left" nowrap><strong>Soccer4D</strong></td><td align="center"><strong>0.217</strong></td><td align="center">0.128</td><td align="center"><strong>0.574</strong></td></tr>
    <tr><td align="left" nowrap>Codex</td><td align="center">0.227</td><td align="center">0.119</td><td align="center">0.665</td></tr>
  </tbody>
</table>

在一场独立测试比赛的 3,528 个有效帧上，计算轨迹拟合前的平均绝对误差。参考球高超过 0.50 米的 701 帧归为高球，其余为低球。Codex 使用 GPT 6.3 Astra（表 4）。

</details>

<details>
<summary><strong>三维足球定位 · ISSIA-Soccer</strong></summary>

<table>
  <thead><tr><th align="left">方法</th><th>覆盖数 ↑</th><th>R@1 m (%) ↑</th><th>平均误差 (m) ↓</th><th>P90 误差 (m) ↓</th></tr></thead>
  <tbody>
    <tr><td align="left" nowrap><strong>Soccer4D</strong></td><td align="center">551</td><td align="center">13.7</td><td align="center">3.195</td><td align="center">5.840</td></tr>
    <tr><td align="left" nowrap>Codex</td><td align="center"><strong>702</strong></td><td align="center">86.8</td><td align="center">0.374</td><td align="center">0.705</td></tr>
    <tr><td align="left" nowrap>Fit-g</td><td align="center">271</td><td align="center">35.1</td><td align="center">0.349</td><td align="center">0.849</td></tr>
    <tr><td align="left" nowrap>轨迹融合与复核</td><td align="center"><strong>702</strong></td><td align="center"><strong>90.1</strong></td><td align="center"><strong>0.326</strong></td><td align="center"><strong>0.613</strong></td></tr>
  </tbody>
</table>

覆盖数和 1 米召回率基于全部 706 个标注，漏检计为未命中。平均误差和 P90 仅统计四种方法共同覆盖的 265 个标注。Fit-g 和融合流程均使用 Codex（GPT 6.3 Astra）识别的触球与弹地事件（表 5）。

</details>

## 使用文档

| 任务 | 文档 |
| --- | --- |
| 准备重建环境 | [工作区 Skill](.agents/skills/soccer-3d-reconstruction/SKILL.md) · [模型与素材](docs/ASSETS.md) |
| 了解重建流程 | [各阶段与中间文件](docs/GUIDE.md) · [训练数据](docs/DATASETS.md) |
| 导出回放 | [WebGL 与 Blender 渲染](docs/BLENDER_RENDERING.md) |

<details>
<summary>源码目录与测试</summary>

[流程指南](docs/GUIDE.md)介绍了各阶段和中间文件。[`soccer_recon/`](soccer_recon/) 存放核心实现，[`scripts/`](scripts/) 提供命令行入口，[`tests/`](tests/) 包含回归测试。在前面创建的环境中运行以下命令即可测试。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q -rs tests/
```

</details>

## 许可说明

Soccer4D 原创代码采用 [MITNC-1.0 许可证](LICENSE)。[第三方代码](third_party/README.md)、模型和数据遵循[各自的许可条款](docs/DATASETS.md#distribution-boundaries)。
