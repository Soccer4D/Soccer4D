# 视觉复核与复现

[新建重建任务](GUIDE.md)后，先确认手头保留的是初版还是复现包。初版可用于重新看图，复现包可用于恢复已确认的结果。以下命令均在仓库根目录的项目环境中运行。

| 目标 | 入口 | 是否请求视觉模型 |
| --- | --- | --- |
| 初版重新复核 | `--review-base` 和独立的输出目录 | Chat 由智能体看图，API 使用所选服务 |
| 继续中断的复核 | 同一初版、输出目录和复核设置 | 复用已通过校验的答复，继续剩余工作 |
| 原样复现 | `--review-bundle` 和原始帧目录或匹配的初版 | 否，恢复已保存的解并验证输出 |
| 使用已有复核结论重新拟合 | `--review-bundle` 和 `--refit-review` | 否，设备及库版本可能引入数值差异 |
| 更新旧场地并保留原有动作和轨迹 | `--review-bundle` 和 `--refresh-pitch` | 否，重新导出并生成复核图 |

## 在 Chat 中复核初版

使用 [Chat 重建流程](GUIDE.md#chat-重建)的初版。下例沿用 25 fps 视频的第 0–99 帧，实际帧号和帧率从初版读取。若初版在其他位置，将 `--review-base` 替换为实际目录。首次复核时选择新的 `--work-dir`。

```bash
python scripts/visual_review.py \
  --review-base outputs/chat_clip --work-dir outputs/chat_clip_reviewed \
  --review-window 60 --review-rounds 2 --review-steps 260
```

若 `outputs/chat_clip_reviewed/review_requests/pending.json` 存在，复核仍在等待智能体处理。按[工作区 Skill 第 5 步](../.agents/skills/soccer-3d-reconstruction/SKILL.md#5-compare-the-replay-to-the-source-and-refine-it)逐窗完成以下操作。

1. 在待处理目录中查看 `system.txt`、`prompt.txt` 以及 `comparison.jpg`、`pose.jpg`、`ball.jpg`、`actors.jpg`。
2. 在对应目录写入 `reply.json`。只有实际对照后确认无需调整时才写 `{}`。需要更多画面时，通过 `detail_frames` 指定源帧号，再检查补图。
3. 每处理完一批就重复相同命令。沿用原初版、输出目录和复核参数。待处理清单消失后，确认已生成 `review_run.json` 和 `prediction_lock.sha256`，再核对最终验收图。

## 继续中断的 API 复核

先按[配置视觉模型](GUIDE.md#配置视觉模型)准备完整配置。下例仅适用于已经按 [API 示例](GUIDE.md#运行与恢复)生成 `outputs/clip/initial/` 并进入视觉复核的任务。初次运行请使用该示例的 `--video` 和 `--visual-review`。这样会向选定的多模态服务发送图像并可能产生费用。

```bash
python scripts/api_reconstruct.py \
  --config configs/vlm_api_config.yaml --model-name example \
  --review-base outputs/clip/initial --work-dir outputs/clip \
  --review-window 60 --review-rounds 2 --review-steps 260
```

续跑时不要再传 `--video`、`--images-dir` 或 `--raw-dir`。若初次运行使用其他配置项、窗口长度、轮数、拟合步数或导出参数，请沿用当时的设置。若手头只有独立初版，`--review-base` 应指向该初版，`--work-dir` 应指向新目录。已锁定的结果不能作为新任务的输出目录。

默认每窗最多 60 帧，最多两轮。100 帧分为两个复核窗口，完整两轮通常有 4 次常规复核请求。初版规划、条件物理复查、补图和格式重试另计。若合并后的状态未变化，复核可提前结束。实际轮次见 `review_run.json`，调用记录见 `api_usage.json`。`mock` 仅可用于联调，不能验证模型看图能力。

## 每轮检查内容

1. 对照原画、预测骨架和真实 WebGL 原机位渲染。球区裁剪覆盖每一帧，全幅对比每窗先选最多 8 帧。短暂出现且遗漏的球员会触发补帧。必要时主动请求更多动作细节。
2. 以源帧号和初版球员 ID 记录可见球心、触球部位、遮挡顺序以及身份和分队证据。结合前后速度、触球、重力飞行与反弹估计隐蔽球位，保留估计标记。区分真实出画和镜头跳切。
3. 将预测网格的旋转映射到相同骨架，保持骨长，根据可见关节、轮廓、地面和触球条件调整动作。球衣与身份按片段证据修正。帧号、配色和动作判断只保存在本片记录中。
4. 合并窗口证据，从同一初版拟合。下一轮复核修订后的渲染，可新增、更新或撤销判断。若最后一轮仍有改动，检查最终验收图，记录未解决的问题。

参见[复核格式](../.agents/skills/soccer-3d-reconstruction/visual-review.md)、[提示词与校验](../soccer_recon/reconstruction/review_schema.py)、[对照图生成](../soccer_recon/reconstruction/review_images.py)、[调度](../soccer_recon/reconstruction/run_visual_review.py)和[求解器](../soccer_recon/reconstruction/visual_review.py)。

## 原样复现已保存的结果

复现需要对应版本的代码、完整复现包和当时使用的原始帧，或与该包匹配的初版。克隆仓库不会得到这些文件。官网演示（包括迪马利亚片段）不能替代这两类输入。

以下两个例子任选一个。二者都使用 [API 重建示例](GUIDE.md#运行与恢复)完成后留下的 `outputs/clip/review_bundle/` 和 `outputs/clip/raw_jsons/`，按帧号与 SHA-256 校验。原始帧必须和保存时逐字节一致。如果要复现自己的 Chat 结果，改用 `outputs/chat_clip_reviewed/review_bundle/` 和 `outputs/chat_clip/raw_jsons/`。换片段时同步修改帧范围与帧率，或省略 `--frame-start`、`--frame-end` 和 `--fps`，让程序从复现包读取。

### Chat 或命令行

> 请按 `soccer-3d-reconstruction` Skill 使用 `outputs/clip/review_bundle` 和 `outputs/clip/raw_jsons`，原样复现第 0–99 帧、25 fps 的已复核结果。输出到新目录，核对复现清单并启动本地网页预览。

```bash
python scripts/visual_review.py \
  --review-bundle outputs/clip/review_bundle --images-dir outputs/clip/raw_jsons \
  --frame-start 0 --frame-end 99 --fps 25 --work-dir outputs/replay
```

### API 入口

```bash
python scripts/api_reconstruct.py \
  --review-bundle outputs/clip/review_bundle --images-dir outputs/clip/raw_jsons \
  --frame-start 0 --frame-end 99 --fps 25 --work-dir outputs/replay_api
```

两个入口均无需 API 密钥。使用 `--images-dir` 时，程序在新输出目录旁创建名称以 `_initial` 结尾的初版目录，二者均需使用新路径。也可将 `--images-dir outputs/clip/raw_jsons` **替换为** `--review-base outputs/clip/initial`，直接使用匹配的初版。

### 验收与预览

- 打开新目录的 `review_run.json`。原样复现时，`different_files` 应为空，`checked_files` 对应的每个条目应为真。校验项取决于 `review_bundle/manifest.json` 中的 `reference_sha256`。若原包包含 GLB，请保留默认导出以校验该文件。
- API 入口的 `api_usage.json` 应包含空的 `api_calls`。文件一致性只说明复现成功，三维精度需要独立评测。
- 若使用 API 入口，将下例中的 `outputs/replay/web` 换成 `outputs/replay_api/web`。在运行命令的机器上访问[本地预览](http://127.0.0.1:8739/)，按 `Ctrl+C` 停止。远程运行时可转发端口，或在复现时追加 `--export-offline-html`，下载 `web/offline_replay.html`。GLB 单独保存。

```bash
python -m http.server 8739 --bind 127.0.0.1 --directory outputs/replay/web
```

## 重新拟合或更新场地

在原样复现命令中选用下列一个参数，并将 `--work-dir` 改为新目录。这两个参数互斥。

- `--refit-review` 复用已保存的判断，重新拟合动作和球轨迹。需要项目的 SMPL-X 资源，默认设备为 `cuda:0`。数值可能变化。处理带旧广告牌的复现包时也会升级场地。
- `--refresh-pitch` 保留已拟合的动作与轨迹，只更新球场。需要已保存的解、匹配的原始帧，以及支持 WebGL2 的 Chromium 和 Playwright。程序跳过旧包中发生变化的 `web/data.json`、`web/scene.glb` 和 `web/pitch_rgb.jpg` 的校验，核对其余参考文件，并创建新复现包。用新包再次原样复现即可校验新文件。

新场地使用与场地平面对齐的草地像素，遮挡与白线位置由附近草皮补齐，白线、球门和球网由渲染器绘制。检查 `comparison.jpg` 中的草皮边缘，留意固定人影、重复边线或图标残留。原样复现历史包时，旧版 GLB 可保留已有几何以匹配校验值。

## 保存与迁移

- 新片复核完成后默认生成 `review_bundle/`。用 `--freeze-review` 可另选保存目录。请同步保留代码版本和原始帧。视频输入应保留本次解码得到的 `raw_jsons/`，重新编码的图片和网页压缩帧不能替代原始输入。若使用图片目录，迁移时确保符号链接的目标文件可用。
- `review_requests/` 保存逐窗材料和答复，`qa/` 保存验收图，`web/visual_review.json` 保存最终证据。在已完成复核的输出目录运行 `sha256sum -c prediction_lock.sha256` 可检查锁定的文件。
- 重新看图需要 Playwright、Chromium 和 WebGL2。需要指定自定义安装时，可设置 `SOCCER_PLAYWRIGHT_NODE`、`SOCCER_PLAYWRIGHT_PACKAGE` 和 `SOCCER_CHROMIUM_EXECUTABLE`。
