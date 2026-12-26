# 从比赛视频重建三维回放

在仓库根目录打开 Bash，激活安装了 Soccer4D 的环境。先按 [README](../README.zh-CN.md#快速开始) 安装依赖，准备[模型与素材](ASSETS.md)。仓库未附带比赛视频、模型权重或预生成的重建结果。

下面用一段至少 100 帧的 25 fps 视频演示。将 `/path/to/clip.mp4` 换成自己的视频路径。第 0–99 帧包含首尾两帧，共 4 秒。请按实际素材修改范围和帧率。每次新建任务都要使用独立的输出目录。

| 需要做什么 | 入口 |
| --- | --- |
| 首次重建一段视频 | 在 Chat 中使用[工作区 Skill](../.agents/skills/soccer-3d-reconstruction/SKILL.md) |
| 用视觉模型批量处理 | 运行 `scripts/api_reconstruct.py` 并指定 `--visual-review` |
| 检查本地流程，不请求在线模型 | 使用下文的 `mock` 示例，仍需本地模型和素材 |
| 复现已保存的结果、重新复核或从中断处继续 | 参见[视觉复核与复现指南](VISUAL_REVIEW.md) |

## Chat 重建

在能查看图片、运行命令的智能体中打开当前仓库，发送 [README 的 Chat 提示词](../README.zh-CN.md#3-在-chat-中重建推荐)。智能体按 Skill 完成预处理、视觉规划、物理检查、初版重建和逐窗复核。要核查中间结果，可以对照以下阶段。

<details>
<summary>手动核查各阶段的命令</summary>

先生成视觉规划材料。若有编号图片，可用 `--images-dir /path/to/frames` 替换 `--video /path/to/clip.mp4`，并将起止帧改为文件名里的帧号。只有同一目录下已有匹配的原图和逐帧推理 JSON 时，才使用 `--raw-dir`。

```bash
python scripts/preprocess.py --video /path/to/clip.mp4 \
  --frame-start 0 --frame-end 99 --fps 25 --work-dir outputs/chat_clip
```

在继续前，按 [Skill 第 2、3 步](../.agents/skills/soccer-3d-reconstruction/SKILL.md) 读取每窗四张图和简报，写好计划。示例默认只有一个规划窗口。若 `vlm_pack/pack_meta.json` 列出了多个窗口，先分别保存 `vlm_plan_chunk_XX.json`，再将下方第一条命令中的 `--plan outputs/chat_clip/vlm_plan.json` 换成 `--merge-chunks`。

```bash
python scripts/reconstruct.py --work-dir outputs/chat_clip --fps 25 \
  --plan outputs/chat_clip/vlm_plan.json --fitg-check
```

查看 `fitg_review.json` 标出的异常和对应原图。按 [Skill 第 4 步](../.agents/skills/soccer-3d-reconstruction/SKILL.md) 确认计划后生成初版。若已有复查补丁，可在下方命令末尾追加 `--reflection-reply outputs/chat_clip/review.json`。例如 `{"uncertain_height_ranges":[[30,42]]}` 只适用于复查确认该报警区间内缺少贴地证据的情况。补丁只能在冲突区内解除高度约束，调整事件时间最多 3 帧。检查相邻弧段是否仍完整。

```bash
python scripts/reconstruct.py --work-dir outputs/chat_clip --fps 25 \
  --plan outputs/chat_clip/vlm_plan.json
```

初版仍需[逐窗视觉复核](VISUAL_REVIEW.md#在-chat-中复核初版)。将 `outputs/chat_clip` 作为初版目录，将复核结果写入另一个目录。检查最终验收图并保留复现包。

</details>

## API 重建

### 本地联调

直接使用仓库[配置模板](../configs/vlm_api_config.example.yaml)中的 `mock`。它用启发式规则生成初版计划，不调用多模态服务，不能代替视觉判断。以下命令仍会对视频运行本地感知、标定、拟合和导出。请先准备全部必需资源。

```bash
python scripts/api_reconstruct.py \
  --config configs/vlm_api_config.example.yaml --model-name mock \
  --video /path/to/clip.mp4 --frame-start 0 --frame-end 99 --fps 25 \
  --work-dir outputs/clip_mock
```

### 配置视觉模型

首次使用时复制模板。已存在的配置不会被下方命令覆盖。

```bash
cp -n configs/vlm_api_config.example.yaml configs/vlm_api_config.yaml
```

编辑 `configs/vlm_api_config.yaml`，为 `models.example` 填写实际可用的视觉模型、服务地址和接口模式。`--model-name example` 选择的是配置项名。通过环境变量提供密钥，例如模板读取 `OPENAI_API_KEY`。只向授权服务发送获准共享的图片。实际请求可能产生费用。

| 服务类型 | `provider` | 配置方式 |
| --- | --- | --- |
| OpenAI 或兼容服务 | `openai` | 按服务选择 `api_mode: chat` 或 `api_mode: responses`，填写与该接口对应的基础地址和密钥变量 |
| Gemini | `gemini` | 使用独立配置项及 `${GEMINI_API_KEY}`，省略 `base_url` 可使用该服务的默认地址 |
| Anthropic | `anthropic` | 使用独立配置项及 `${ANTHROPIC_API_KEY}`，省略 `base_url` 可使用该服务的默认地址 |

切换服务时，选用对应的完整配置项。仅覆盖 `--provider` 或 `--model` 仍可能沿用默认配置的地址和密钥。不要将实际密钥写入命令、配置文件或仓库。

### 运行与恢复

```bash
python scripts/api_reconstruct.py \
  --config configs/vlm_api_config.yaml --model-name example \
  --video /path/to/clip.mp4 --frame-start 0 --frame-end 99 --fps 25 \
  --work-dir outputs/clip --visual-review \
  --review-window 60 --review-rounds 2 --review-steps 260
```

从新素材运行时，省略 `--visual-review` 将只生成初版。`--no-reflection` 仅跳过初版的条件物理复查。已进入视觉复核后中断时，按[断点续跑说明](VISUAL_REVIEW.md#继续中断的-api-复核)保留已完成的窗口，不要把上面的新建命令再运行一遍。

## 各阶段与判断依据

| 阶段 | 输入与判断 | 可检查的结果 |
| --- | --- | --- |
| 预处理 | 原图或已有推理结果，白线中心、静态镜头 k1 和亚像素球心 | `vlm_pack/pack_meta.json` 中的 `refine_summary.method1` |
| 视觉规划 | 每窗四张拼图及 `llm_brief.json`，使用源帧号 | 单窗 `vlm_plan.json` 或多窗 `vlm_plan_chunk_XX.json` |
| 物理检查 | 被动运动至少 8 帧且首末时间差至少 0.36 秒，分别求解相邻弹跳 | 拒绝原因、射线二次拟合结果、重投影误差与疑似错误贴地 |
| 初版物理复查 | 用相关原窗口拼图与简报检查物理段，API 最多追加一次请求 | 有修改时保留 `vlm_plan_before_review.json` |
| 初版动画和网页 | 共享双参考球轨迹、SMPL-X 骨架与球衣材质 | `web/`、`qa/` 及 `reconstruct_summary.json` |
| 原画与渲染复核 | 鉴别可见球心与遮挡，检查球衣和身份，从预测姿态拟合可见关节，再对照新渲染 | `review_requests/`、`review_run.json`、`review_bundle/`、最终 `web/` |

**帧号与分窗**　按闭区间处理。默认 4.5 秒均衡分窗，重叠 1 秒。预处理和 API 入口都可指定 `--max-chunk-s 6 --chunk-overlap-s 1 --fixed-chunks`，25 fps 下每窗 150 帧，向前移动 125 帧，最后一窗按剩余长度截断。重叠区按核心帧归属去重。起始源帧对应网页 0 秒。

**标定与缓存**　用未参与拟合的图像分区校验静态相机。完整支持集和留出集的白线均方根误差都需改善至少 3%，同时限制边缘退化并检查镜头可逆性。证据不足时保留针孔模型。API 的 `--reuse-preprocess` 校验输入目录、帧范围、帧率、分窗和相机缓存。旧版标定会重新计算，`--force-refine` 优先。移动镜头沿用针孔与光流传播。

**足球**　遇到 `flag_rejected` 时，查看 `reject_reason` 和 `ray_fallback`。没有有效物理解的段保留空值。若前后有可信触球且间隔有明确空中运动记录，双参考求解会连续处理起脚至接球，出画仍然隐藏。仅对已接受的拟合用 `trust_scale` 控制权重。 `allow_lateral_spin` 限制物理解的权重，不估算旋转速度。

**滚地证据**　当较可信的检测在约 0.32 秒以上持续给出至少 0.9 米的高度先验，检查是否有贴地阴影、衰减弹跳或接应球员的脚下触球。视觉上仍有歧义时设置 `uncertain_height_ranges`，同时解除对应的 `straight` 物理解和 `ground_roll_ranges`。明确解除约束的帧使用单参考求解器的高度权重，保留已确认的触球、弹地与相邻运动约束。单独的高先验只触发复查。

**球员**　每个球员 ID 可对应多个动作。使用 `event_frame` 定位触球，`start/end` 指定持续区间。明确脚侧、球位可达时，局部修正髋、膝、踝并保持支撑脚和骨盆。胸部转向通过脊柱调整。 `mesh_trust=1` 保持原姿态。 `role` 可明确标注门将或裁判。查看 `player_pose_summary[].mesh_stats.pose_events` 中的影响帧数、球心与脚尖距离和跳过原因。

## 输出目录

下列路径以启用视觉复核的 API 示例 `outputs/clip/` 为根目录。Chat 示例将初版和复核结果分别保存在 `outputs/chat_clip/` 和 `outputs/chat_clip_reviewed/`。API 省略 `--visual-review` 时，初版直接位于指定工作目录，未生成复核记录。

| 路径 | 用途 |
| --- | --- |
| `raw_jsons/` | 对应的原始帧及逐帧感知、标定结果。图片可能是符号链接 |
| `vlm_pack/`、`vlm_plan.json` | 规划拼图、数值简报、窗口元数据和合并计划 |
| `initial/` | 初版回放、初版摘要及复查输入。保留原工作目录中的链接目标 |
| `review_requests/`、`review_run.json` | 每窗材料与回复、各轮实际改动和验收记录 |
| `reconstruct_summary.json`、`qa/` | 最终统计和验收图 |
| `web/` | 复核后的回放、轨迹和相机参数 |
| `review_bundle/`、`prediction_lock.sha256` | 复现包及输出校验清单 |
| `api_usage.json` | API 调用记录与供应商返回的用量信息 |

## 验收与测试

- 对照每个窗口的首帧、原图和回放时间，检查 `qa/qa_verify.jpg`、`qa/qa_pose_mesh.jpg` 和页面上的深度提示。最终摘要给出深度告警、重投影误差中位数和观测数量。初版摘要另含物理解拒绝原因、飞行回退和贴地冲突等诊断。较小的二维重投影误差无法证明三维精度。
- 锁定结果后再使用真值。按绝对帧号和画面内有效标注比较，报告覆盖率和配对帧数。使用 `web/tracks.csv` 的状态或 `web/data.json` 中的 `ballVisible` 过滤画外外推值。单列事后剔除帧。球员框底距离仅是代理指标，关节准确性需要独立姿态真值。
- `--export-offline-html` 可生成 `web/offline_replay.html`。视觉复核版的 GLB 单独保存在 `web/scene.glb`。`--no-glb` 跳过 GLB，`--render-videos` 需要 FFmpeg。网页和原机位视频使用标定得到的镜头畸变参数，标准 glTF 相机采用针孔投影。更多导出方式见[渲染说明](BLENDER_RENDERING.md)。

在项目环境中运行回归测试。浏览器用例需要 Playwright 和 Chromium，`-rs` 显示跳过原因。

```bash
python -m pip install -e ".[dev]"
python -m playwright install chromium
python -m pytest -q -rs tests/
```
