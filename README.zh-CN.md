<h1 align="center">Soccer4D</h1>
<p align="center"><strong>融合专项感知与视觉语言推理的单目足球比赛重建</strong></p>
<p align="center">
  <a href="https://soccer4d.github.io/">项目主页</a> ·
  <a href="https://soccer4d.github.io/#interactive-examples">交互演示</a> ·
  <a href="https://soccer4d.github.io/#abstract">论文摘要</a> ·
  <a href=".agents/skills/soccer-3d-reconstruction/SKILL.md">重建 Skill</a> ·
  <a href="README.md">English</a>
</p>

**Soccer4D 从单机位足球转播中重建随时间变化的三维场景。** 足球轨迹、球员位置和身体姿态都在同一个球场坐标系中。你可以在射门瞬间暂停，把视角转到射门球员身后，查看足球和触球脚的相对位置。切换视角时，原片和三维场景始终停在同一帧。

<p align="center">
  <a href="https://soccer4d.github.io/#motion"><img width="32%" alt="凌空抽射中的球员姿态" src="https://soccer4d.github.io/replay/lab/pose.jpg"></a>
  <a href="https://soccer4d.github.io/#trajectory"><img width="32%" alt="足球的三维飞行轨迹" src="https://soccer4d.github.io/replay/lab/flight.jpg"></a>
  <a href="https://soccer4d.github.io/#interactive-examples"><img width="32%" alt="从球员身后回看比赛" src="https://soccer4d.github.io/replay/lab/orbit.jpg"></a>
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
| [重建自己的视频](#重建自己的视频) | 本仓库代码、01–03 资源包，以及支持看图的智能体或模型 API。 |
| [复现已保存的重建结果](#复现已保存的重建结果) | 复现包及其对应的原始帧，无需重新调用模型。 |
| [在本地运行演示](#在本地运行演示) | 在线四段请使用[网站仓库](https://github.com/Soccer4D/soccer4d.github.io)，另一套六段本地样例使用 05 包。 |

## 重建自己的视频

选择一段球场标线清晰、没有切换机位的连续镜头。第一次建议截取传球或射门前后的几秒，保留原始帧率，每次使用新的输出目录。

### 1. 准备资源包

**RC3 资源包的公开下载链接尚未发布。** 如需重建新视频，请向项目维护者获取 **01、02、03** 三个包。运行上面的四段公开演示无需这些资源包。[资源清单](docs/ASSETS.md)列出了文件名、大小和 SHA-256 校验值。

| 资源包 | 内容 | 用途 |
| --- | --- | --- |
| `01_weights_perception_calib.tar.gz` | 感知网络和相机标定权重 | 重建新片段 |
| `02_weights_smplx_body.tar.gz` | SMPL-X 中性人体模型与平均姿态参数 | 重建新片段 |
| `03_assets_player_appearance.tar.gz` | 人体网格、球衣模板和外观贴图 | 重建新片段 |
| `04_assets_blender_stadium.tar.gz` | Blender 球场素材 | 可选的离线渲染 |
| `05_demo_clips_bundle.tar.gz` | 另一套六段本地回放与复核记录 | 可选的本地样例 |

### 2. 安装运行环境

示例使用 Linux、Bash 和 Python 3.10。克隆后，后续命令均在仓库根目录运行。推理默认使用 `cuda:0`。请选用与显卡和驱动兼容的 PyTorch 和 torchvision。视觉复核需要支持 WebGL2 的 Chromium，导出视频还需要 FFmpeg。

```bash
git clone https://github.com/Soccer4D/Soccer4D.git
cd Soccer4D
conda create -n soccer4d python=3.10 -y
conda activate soccer4d
python -m pip install -e ".[review]"
python -m playwright install chromium
```

将 `PACKS` 改为存放压缩包的目录。安装脚本会先按[仓库中的校验值](configs/asset_checksums.txt)核对所有选中的文件，再解压到仓库。脚本不会联网下载。

```bash
PACKS=/path/to/release_packages
python scripts/setup_assets.py --packages-dir "$PACKS" --only 01_ 02_ 03_
```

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

**05 包中的六段本地样例。** 用 Ctrl+C 停止前一个服务。回到重建仓库根目录，按上文设置 `PACKS`，执行以下命令，再通过同一端口打开[本地样例库](http://127.0.0.1:8765/)。

```bash
python scripts/setup_assets.py --packages-dir "$PACKS" --only 05_
python demo/serve.py 8765 --local
```

## 渲染回放

WebGL、Blender V1 和 Blender 光追共用球员动作、足球轨迹和相机数据。切换渲染方式无需重新重建。录制 WebGL 回放时，请使用复核后的 `web/` 目录。

```bash
python scripts/render_webgl.py --web-dir outputs/clip/web --out-mp4 outputs/clip/replay.mp4
```

<details>
<summary>渲染两个 Blender 版本</summary>

安装 Blender 4.2 和 FFmpeg，并将 `BLENDER_BIN` 设为 Blender 可执行文件的路径。下面的示例使用 0 号 GPU 和 04 包。先复制一份展示用目录，保留已核验的原始输出。

```bash
export BLENDER_BIN=/path/to/blender
python scripts/setup_assets.py --packages-dir "$PACKS" --only 04_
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
