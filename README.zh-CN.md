<h1 align="center"><img src="demo/mark.svg" alt="" width="32" height="32" align="absmiddle"> &nbsp;Soccer4D</h1>
<p align="center"><strong>融合专项感知与视觉语言推理的单目足球比赛重建</strong></p>
<p align="center">
  <a href="https://soccer4d.github.io/"><img src="docs/media/site-zh.svg" alt="项目主页" height="32" width="108" align="middle"></a>
  <a href="https://arxiv.org/abs/2612.42206"><img src="docs/media/paper-zh.svg" alt="论文 arXiv" height="32" width="108" align="middle"></a>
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

<p align="center"><a href="#快速开始">快速开始</a> &nbsp;·&nbsp; <a href="#渲染回放">渲染回放</a> &nbsp;·&nbsp; <a href="#感知模型">感知模型</a> &nbsp;·&nbsp; <a href="#-基准评测">基准评测</a> &nbsp;·&nbsp; <a href="#使用文档">使用文档</a></p>

## 快速开始

从自己的比赛视频中选取一次传球或射门，重建几秒钟的三维回放。请选用球场标线清晰、没有切换机位的连续镜头。

开始前，请先在 [SMPL-X 官网](https://smpl-x.is.tue.mpg.de/download.php)注册账号。下载和使用人体模型时，请遵守[模型许可](https://smpl-x.is.tue.mpg.de/modellicense.html)。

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

后续命令均在仓库根目录运行。视觉复核需要支持 WebGL2 的 Chromium。导出 MP4 还需安装带 `libx264` 的 FFmpeg。

### 2. 下载重建资源

**下载感知模型。** 创建以下目录，把 [Soccer4D 联合模型](https://drive.google.com/file/d/1rlKYQu2JzWkNLuw6zqclE36u8lONZJHI/view?usp=drive_link) 保存为 `weights/soccer_yolo_unified.pt`。

```bash
mkdir -p weights/pnlcalib assets/smplx
```

**从官方渠道获取其他资源。** 登录下表中的 SMPL-X 官网，下载中性人体模型并解压到指定位置。下方命令会下载标定权重和平均参数。

| 来源 | 下载内容 | 放置位置 |
| --- | --- | --- |
| [PnLCalib](https://github.com/mguti97/PnLCalib#weights) | [SV_kp](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp) 和 [SV_lines](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines) | `weights/pnlcalib/` |
| [SMPL-X](https://smpl-x.is.tue.mpg.de/download.php) | 注册登录并按授权条款下载，解压后取中性人体的 **NPZ** 文件 | `assets/smplx/SMPLX_NEUTRAL.npz` |
| [OpenMMLab](https://github.com/open-mmlab/mmhuman3d/blob/main/docs/getting_started.md) | [平均姿态与体形参数](https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz)（建议下载） | `assets/smpl_mean_params.npz` |

```bash
PNL=https://github.com/mguti97/PnLCalib/releases/download/v1.0.0
curl -fL "$PNL/SV_kp" -o weights/pnlcalib/SV_kp
curl -fL "$PNL/SV_lines" -o weights/pnlcalib/SV_lines
curl -fL https://openmmlab-share.oss-cn-hangzhou.aliyuncs.com/mmhuman3d/models/smpl_mean_params.npz \
  -o assets/smpl_mean_params.npz
```

**生成基础球员。** 在仓库根目录运行一次以下命令。脚本读取本地的 `SMPLX_NEUTRAL.npz`，生成 `assets/appearance/smplx_pbr_mesh.bin`。仓库已包含[无品牌球衣模板](web_template/kit_template.png)，默认回放无需人脸或球衣照片。

```bash
python scripts/build_player_mesh.py
```

<details>
<summary>检查六个必需文件</summary>

在仓库根目录运行以下命令，只会列出缺失或为空的文件。要核对具体版本，请比对 [SHA-256 校验值](docs/ASSETS.md#file-checksums)。

```bash
for file in weights/soccer_yolo_unified.pt weights/pnlcalib/{SV_kp,SV_lines} \
            assets/smplx/SMPLX_NEUTRAL.npz assets/appearance/smplx_pbr_mesh.bin web_template/kit_template.png
do
  test -s "$file" || echo "Missing or empty: $file"
done
```

</details>

详见[资源清单](docs/ASSETS.md#public-download-checklist)和[球员与球衣外观](docs/ASSETS.md#player-appearance)。通用 YOLO 权重无法替代 Soccer4D 联合模型。仅训练或评测时需要[训练数据集](docs/DATASETS.md)。

### 3. 运行重建

以下两种方式任选其一，底层共用同一套相机标定、感知网络、物理求解器与视觉复核流程。

#### 方式一：在 Chat 中重建（推荐）

在能查看图片和执行命令的智能体里打开项目，发送一句话即可。

> 请按 `soccer-3d-reconstruction` 重建 `clip.mp4`，复核重点球员的动作和触球，保存复现包并打开本地预览。

如果输入是编号图片，请说明目录和原始帧率，例如 `frames/`（50 fps）。只重建一段时再注明起止帧号。

如果智能体没有自动找到 Skill，可以让它读取当前仓库的 [SKILL.md](.agents/skills/soccer-3d-reconstruction/SKILL.md)。

#### 方式二：通过视觉模型 API 重建

首次运行时复制配置文件。在 `example` 配置项下填写模型和服务地址，通过环境变量提供 `OPENAI_API_KEY`。这条路径会向配置的服务商发送图像，可能产生费用。请使用获准共享的素材。

```bash
cp -n configs/vlm_api_config.example.yaml configs/vlm_api_config.yaml
```

**视频**会自动读取帧率。

```bash
python scripts/api_reconstruct.py --video clip.mp4 --preview
```

**编号图片**需要注明原始帧率。

```bash
python scripts/api_reconstruct.py --images-dir frames --fps 50 --preview
```

默认处理整个片段。只重建视频前 100 帧时，加 `--frame-start 0 --frame-end 99`。起止帧均包含在内，视频从第 0 帧开始，图片沿用文件名里的帧号。

#### 选择修正轮数（Chat 和 API）

两种方式默认开启视觉复核，**最多修正两轮**。省略 `--review-rounds` 等同于 `--review-rounds 2`。最终只读验收不占修正轮数。

| API 参数 | Chat 提示词可加 | 修正后如何处理 |
| --- | --- | --- |
| `--review-rounds 1` | 只做一次联合修正，随后只读验收。 | 验收新渲染。发现问题也只记录，不再修改。 |
| `--review-rounds 2`（默认） | 最多修正两轮。 | 首轮后复查新渲染。有新的实质性修订时才再次拟合，并对新结果做只读验收。否则首轮复查即为最终验收。 |

<details>
<summary>复制两种模式的 API 命令</summary>

**一次联合修正**

```bash
python scripts/api_reconstruct.py --video clip.mp4 --review-rounds 1 --preview
```

**最多两轮修正（默认）**

```bash
python scripts/api_reconstruct.py --video clip.mp4 --review-rounds 2 --preview
```

</details>

两种模式都会在 `qa/pose_audit.json` 中记录未解决和无法确认的问题。只生成初版可用 `--no-visual-review`。详见[请求量和费用估算](docs/VISUAL_REVIEW.md#estimate-api-usage)。

<details>
<summary>视觉复核如何逐窗执行（两种方式共用）</summary>

规划阶段先按约 4.5 秒一段分窗，相邻片段重叠 1 秒。视觉复核另按每窗最多 60 帧进行。球的局部特写覆盖每一帧。全幅对比每窗先选最多 8 帧，若漏掉短暂出现的球员，系统会自动补帧。

`pose_sequence_*.jpg` 按需分页，逐帧展示重点球员，在触球、扑救和交叠前后可同时展示多人。复核时会对比头部特写与全身动作，按需补看细节，逐项填写 `pose_checks`。若一轮没有改动，复核就会结束。若最后一轮改变了拟合结果，仅对有动作复核目标的窗口再做一轮只读验收。示例与覆盖范围见[复核指南](docs/VISUAL_REVIEW.md)。

</details>

### 4. 检查重建结果

Chat 会打开本地预览。API 加 `--preview` 时，打开终端显示的链接即可，按 `Ctrl+C` 停止服务。远程运行时请转发对应端口。批处理可省略 `--preview`。

API 每次会在 `outputs/` 下新建目录。下文中的 `outputs/clip` 请替换为终端显示的目录。回放在 `web/`，复现包在 `review_bundle/`。另见[断点续跑](docs/VISUAL_REVIEW.md#resume-an-interrupted-api-review)和[并行与耗时统计](docs/GUIDE.md#parallel-execution-and-timing)。

<details>
<summary>重新打开回放并检查导出文件</summary>

将服务目录指向复核版 `web/`，运行以下命令后打开[本机预览](http://127.0.0.1:8739/)。

```bash
python -m http.server 8739 --bind 127.0.0.1 --directory outputs/clip/web
```

| 复核输出目录中的文件 | 检查内容 |
| --- | --- |
| `web/` 和 `qa/` | 对照原片检查帧号和时序，重点查看脚与球的接触、遮挡和分段边界处的球员身份。 |
| `reconstruct_summary.json` 和 `review_run.json` | 检查深度告警、重投影误差中位数及其观测数，以及每轮复核的改动。 |
| `qa/pose_audit.json` | 查看[动作验收状态](docs/VISUAL_REVIEW.md#check-the-final-poses)、遗漏的帧和目标、未修正的错误及证据不足的判断。 |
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

安装 Blender 4.2 和 FFmpeg。下例使用 0 号 GPU，并在回放副本上生成球员网格和贴图。默认使用程序绘制的球衣，想自定义外观可参考[球员与球衣外观](docs/ASSETS.md#player-appearance)。以下命令同时下载广告牌和看台贴图。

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

## 感知模型

Soccer4D 统一感知模型（`weights/soccer_yolo_unified.pt`，基于 YOLO11x-P2 骨干）在单个权重文件中同时完成 **4 类二维检测**（足球 `ball`、球员 `player`、门将 `goalkeeper`、裁判 `referee`）、**三维 SMPL-X 球员网格估计**与**单目三维球高估计**。你可以直接用它对图片或视频做独立推理，也可以按下方两阶段方案重新训练。

### 1. 训练数据集与下载方式

第一阶段在三个公开数据集上联合训练四类检测头与三维 SMPL-X 网格头；第二阶段冻结第一阶段权重，在转播或多视角三维球数据上训练因果三维球高头（所有数据集请保存在 Git 仓库之外或保持未跟踪）：

| 数据集 | 训练阶段与监督信号 | 获取与下载方式 | 本地目录 |
| --- | --- | --- | --- |
| [WorldPose](https://eth-ait.github.io/WorldPoseDataset/) | 第一阶段：二维人体框与三维 SMPL-X 网格 | 在 [WorldPose 项目主页](https://eth-ait.github.io/WorldPoseDataset/)提交数据申请并同意视频使用协议，下载后放置 `split_assignment.json`、`splits/training_supervised.txt`、`frames/<clip>/` 和 `annotations/<clip>/`。 | `data/worldpose/data/worldpose_full_20261013/`（或通过 `SOCCER4D_WORLDPOSE_ROOT` 指定） |
| [SoccerNet-v3](https://www.soccer-net.org/data) | 第一阶段：转播画面二维人员与足球检测 | 在 [SoccerNet 数据页面](https://www.soccer-net.org/data)注册并签署 NDA，按官方 `SoccerNetDownloader` 说明下载 v3 图像与 `Labels-v3.json`。 | `data/soccernet_v3/` |
| [ISSIA-CNR Soccer](https://pspagnolo.jimdofree.com/download/) | 第一阶段（二维检测）与第二阶段（三维球高） | 从 [ISSIA-CNR 下载页面](https://pspagnolo.jimdofree.com/download/)获取 6 机位视频（`original/videos`）及 ViPER XGTF 标注（`original/annotations`）；如需训练球高头，还可从 [SoccerNet-v3D v1.0.0](https://github.com/mguti97/SoccerNet-v3D/releases/tag/v1.0.0) 下载 `ISSIA-3D.csv` 和 `issia_calibration.json`。 | `data/issia_soccer/` |
| **Dual-View Broadcast**（自建） | 第二阶段：转播视角三维球高（7 场比赛、860 段、93 万帧） | 因比赛转播版权限制不公开分发。可按下方双视角三角化流程基于同步转播+全景战术画面自行构建，或直接使用公开的 ISSIA-CNR Soccer 训练第二阶段。 | — |

**三维足球位置标注方法（Dual-View Broadcast）。** 该数据集将每场比赛的主转播画面与同步宽视角全景战术画面配对（共 7 场比赛，按 5 / 1 / 1 划分训练/验证/测试集，得到 45,461 / 8,274 / 3,708 个有效 25 帧三维球窗口）。先用 [PnLCalib](https://github.com/mguti97/PnLCalib) 将两路同步视角标定到同一球场坐标系，再用 SoccerNet-v3D 检测器分别定位两路画面中的二维球心，最后参考 [SoccerNet-v3D](https://github.com/mguti97/SoccerNet-v3D) 对两条标定后的视线进行**双视角三角化**，从而自动获得公制三维球坐标与球高标注。

**预训练骨干与教师模型（训练前准备）。** `YOLO11x` 与 `SoccerNet-v3D` 球检测器都是标准 Ultralytics 权重（环境已通过 `pip` 安装 `ultralytics`，只需下载 `.pt` 文件）；`SoccerMaster` 未发布为 `pip` 包，因此除权重外还需克隆其源码仓库供脚本导入模型定义。

| 模型 | 用途 | 需要准备 | 放置路径 |
| --- | --- | --- | --- |
| [YOLO11x](https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11x.pt) | 骨干迁移学习（及可选裁判过滤） | 仅下载 `.pt` 权重 | `weights/yolo11x.pt` |
| [SoccerNet-v3D](https://github.com/mguti97/SoccerNet-v3D/releases/tag/v1.0.0) | 二维足球伪标签（转播 & ISSIA） | 仅下载 `.pt` 权重 | `weights/yolo-sn-ball-opt.pt`、`weights/yolo-issia-ball-opt.pt` |
| [SoccerMaster](https://github.com/haolinyang-hlyang/SoccerMaster) | 人员角色伪标签（球员/门将/裁判） | 克隆源码仓库 + 下载 [Hugging Face 权重](https://huggingface.co/xleprime/SoccerMaster)（无需另下 SigLIP2） | 源码：`third_party/SoccerMaster`（或 `SOCCER4D_SOCCERMASTER_ROOT`）；权重：`weights/soccermaster/` |

```bash
# 下载三个 YOLO 权重
mkdir -p weights
curl -fL https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11x.pt -o weights/yolo11x.pt
SN3D=https://github.com/mguti97/SoccerNet-v3D/releases/download/v1.0.0
curl -fL "$SN3D/yolo-sn-ball-opt.pt" -o weights/yolo-sn-ball-opt.pt
curl -fL "$SN3D/yolo-issia-ball-opt.pt" -o weights/yolo-issia-ball-opt.pt

# 克隆 SoccerMaster 源码（权重请从 https://huggingface.co/xleprime/SoccerMaster 下载到 weights/soccermaster/）
git clone --depth 1 https://github.com/haolinyang-hlyang/SoccerMaster.git third_party/SoccerMaster
```

### 2. 模型训练

先运行可复现的伪标签生成流水线（`soccer_recon.perception.pseudo_label_pipeline`），完成 WorldPose 的 SMPL-X 3D→2D 人体框投影、ISSIA 机位对齐校验以及三个公开数据集的统一四类标签对齐；再构建联合索引并训练检测头与三维 SMPL-X 网格头。训练时 `issia_soccer` 与 `soccernet_v3` 批次仅更新检测分支，`worldpose` 批次联合更新检测分支与三维网格头。

```bash
# 1) 生成 WorldPose 投影框、ISSIA 机位对齐文件与统一四类伪标签
python -m soccer_recon.perception.pseudo_label_pipeline.precompute_worldpose_gt \
  --worldpose-root data/worldpose/data/worldpose_full_20261013
python -m soccer_recon.perception.pseudo_label_pipeline.verify_issia_alignment \
  --issia-root data/issia_soccer
python -m soccer_recon.perception.pseudo_label_pipeline.run_pseudo_labels \
  --mode public --num-gpus 8
# 可选：汇总校验并生成 manifest.json
python -m soccer_recon.perception.pseudo_label_pipeline.run_pseudo_labels --mode summarize

# 2) 构建三个公开数据集的统一 train/val/test 索引
python -m soccer_recon.perception.data.prepare_index \
  --out-dir outputs/data_index \
  --issia-root data/issia_soccer \
  --soccernet-root data/soccernet_v3 \
  --worldpose-root data/worldpose/data/worldpose_full_20261013

# 3) 单卡训练第一阶段检测头 + 三维 SMPL-X 网格头
python -m soccer_recon.perception.train \
  --index-dir outputs/data_index \
  --pretrained-yolo11x weights/yolo11x.pt \
  --run-dir outputs/soccer_yolo/exp1 --device cuda:0

# 或多卡 DDP 训练（以 8 卡为例）
torchrun --nproc_per_node=8 -m soccer_recon.perception.train \
  --index-dir outputs/data_index \
  --pretrained-yolo11x weights/yolo11x.pt \
  --run-dir outputs/soccer_yolo/exp1
```

分数据集运行模式（`public-issia`、`public-snv3`、`public-wp`、`verify`）、伪标签可视化抽检（`build_viz_webapp`）及环境变量覆盖说明见 [docs/DATASETS.md](docs/DATASETS.md)。

<details>
<summary>在 ISSIA-Soccer 上训练球高头并导出统一推理权重</summary>

使用训练权重（`last.pt`）在 ISSIA-Soccer 上提取冻结特征缓存，训练 3 组随机种子的球高头集成，最后合并导出为不含 SMPL-X 参数缓冲区的单一推理权重。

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

### 3. 独立推理

可直接使用 `weights/soccer_yolo_unified.pt` 对单张图片、编号帧目录（`--mode sequence`）或视频（`--mode video`）执行推理，输出紧凑 JSON/JSONL 结果及可选的可视化叠加图/视频。

```bash
# 单图推理：二维检测 + 三维 SMPL-X 网格 + 球高 + PnLCalib 相机标定 + 可视化
python -m soccer_recon.perception.infer_unified \
  --mode image \
  --checkpoint weights/soccer_yolo_unified.pt \
  --input /path/to/frame.jpg \
  --output outputs/perception/frame_pred.json \
  --save-vis outputs/perception/frame_vis.jpg \
  --run-pnlcalib

# 视频推理（输入为编号帧目录时将 --mode video 改为 --mode sequence）
python -m soccer_recon.perception.infer_unified \
  --mode video \
  --checkpoint weights/soccer_yolo_unified.pt \
  --input /path/to/clip.mp4 \
  --output outputs/perception/clip_pred.jsonl \
  --save-vis outputs/perception/clip_vis.mp4 \
  --run-pnlcalib
```

如果只需要更快的纯二维检测，可追加 `--disable-mesh`；若不需要相机标定与世界坐标下的三维球/球员位置，可省略 `--run-pnlcalib`。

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

## 引用

如果你在研究中使用了 Soccer4D，请引用[我们的论文](https://arxiv.org/abs/2612.42206)。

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

## 许可说明

Soccer4D 原创代码采用 [MITNC-1.0 许可证](LICENSE)。[第三方代码](third_party/README.md)、模型和数据遵循[各自的许可条款](docs/DATASETS.md#distribution-boundaries)。
