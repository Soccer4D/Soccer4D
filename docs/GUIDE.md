# Reconstruct a 3D replay from a match video

Follow the [quick start](../README.md#quick-start) to install Soccer4D and download the [models and assets](ASSETS.md). Activate the project environment and run the commands below in Bash from the repository root. Supply your own footage. The repository does not include model weights or precomputed reconstructions.

These examples use frames 0–99 of a 25 fps video, a four-second sequence including both endpoints. Replace `/path/to/clip.mp4`, the frame range and the frame rate with your own values. Check each video's timestamps, frame count and duration before setting `--fps`. Preserve fractional rates and document any resampling of variable-rate footage. Use a fresh output directory for each new run.

An explicit `--fps` takes priority. Video input defaults to the average frame rate of the video stream. Supply the original frame rate when using numbered images or raw records with `scripts/api_reconstruct.py`. The underlying Python modules retain the 25 fps fallback for these inputs. In Chat, `scripts/reconstruct.py` uses the rate from `vlm_pack/pack_meta.json` when `--fps` is omitted.

| Goal | Where to start |
| --- | --- |
| Reconstruct your first clip | Use the [workspace Skill](../.agents/skills/soccer-3d-reconstruction/SKILL.md) in Chat. |
| Process clips with a vision model | Run `python scripts/api_reconstruct.py --video clip.mp4 --preview`. |
| Test the local pipeline without calling a remote model | Run the [local smoke test](#local-smoke-test) with the required models and assets. |
| Resume a review or reproduce a saved result | Follow the [review and reproduction guide](VISUAL_REVIEW.md). |

## Chat reconstruction

Open the repository with an agent that can inspect images and run commands. Send the [Chat prompt](../README.md#option-a-in-chat-recommended). The Skill guides the agent through preprocessing, visual planning, physics checks, the initial reconstruction and visual review of each window.

<details>
<summary>Inspect the intermediate results manually</summary>

First, prepare the images and summaries for visual planning. For numbered frames, replace `--video /path/to/clip.mp4` with `--images-dir /path/to/frames` and use the frame IDs in the filenames. Use `--raw-dir` only when the directory already contains the original images and their matching per-frame prediction JSON files.

```bash
python scripts/preprocess.py --video /path/to/clip.mp4 \
  --frame-start 0 --frame-end 99 --fps 25 --work-dir outputs/chat_clip
```

Before continuing, follow [steps 2 and 3 of the Skill](../.agents/skills/soccer-3d-reconstruction/SKILL.md). Inspect all four image sheets and the brief for each planning window, then write the plan. This example fits in one window. If `vlm_pack/pack_meta.json` lists several windows, save a `vlm_plan_chunk_XX.json` file for each one and replace `--plan outputs/chat_clip/vlm_plan.json` with `--merge-chunks` in the next command.

```bash
python scripts/reconstruct.py --work-dir outputs/chat_clip --fps 25 \
  --plan outputs/chat_clip/vlm_plan.json --fitg-check
```

Compare the warnings in `fitg_review.json` with the corresponding source frames. Confirm the plan as described in [step 4 of the Skill](../.agents/skills/soccer-3d-reconstruction/SKILL.md) and generate the initial reconstruction.

If you have a review patch, append `--reflection-reply outputs/chat_clip/review.json` to the command below. For example, use `{"uncertain_height_ranges":[[30,42]]}` only if the flagged frames lack visual evidence of ground contact. A patch can release height constraints only in the disputed interval and shift events by at most three frames. Check that adjacent flight segments remain intact.

```bash
python scripts/reconstruct.py --work-dir outputs/chat_clip --fps 25 \
  --plan outputs/chat_clip/vlm_plan.json
```

[Review each window](VISUAL_REVIEW.md#review-an-initial-reconstruction-in-chat) of the initial result in `outputs/chat_clip`. Write the reviewed version to a separate directory. Inspect every `pose_sequence_*.jpg` and `gait_sequence_*.jpg` page alongside the four review sheets. For each target in `brief.json`, follow the selected player across the frames and record `pose_checks`. Complete any detail requests and final verification, then inspect the final comparison images and keep the review bundle.

</details>

## API reconstruction

### Local smoke test

The `mock` profile in the [example configuration](../configs/vlm_api_config.example.yaml) uses heuristics to draft the plan and makes no remote model calls. It runs local perception, calibration, fitting and export, so download all required assets first. A successful smoke test does not validate visual reasoning.

```bash
python scripts/api_reconstruct.py \
  --config configs/vlm_api_config.example.yaml --model-name mock \
  --video /path/to/clip.mp4 --frame-start 0 --frame-end 99 --fps 25 \
  --work-dir outputs/clip_mock
```

### Configure a vision model

Create a working copy of the configuration. The command preserves an existing file.

```bash
cp -n configs/vlm_api_config.example.yaml configs/vlm_api_config.yaml
```

In `configs/vlm_api_config.yaml`, set the model, endpoint and API mode under `models.example`. The script reads `default_model` unless you pass `--model-name` to select a different profile. Supply credentials through environment variables such as `OPENAI_API_KEY`. Send images only to a service authorized to process them. Provider charges may apply.

| Service | `provider` | Settings |
| --- | --- | --- |
| OpenAI or a compatible endpoint | `openai` | Choose `api_mode: chat` or `api_mode: responses` and set the matching base URL and API key variable. |
| Gemini | `gemini` | Use a separate entry with `${GEMINI_API_KEY}`. Omit `base_url` to use the default endpoint. |
| Anthropic | `anthropic` | Use a separate entry with `${ANTHROPIC_API_KEY}`. Omit `base_url` to use the default endpoint. |

When switching services, select the complete profile for that provider. Overriding only `--provider` or `--model` can leave the previous endpoint and API key in use. Keep secrets out of command lines, configuration files and Git.

### Run an API reconstruction

For the whole video, run `python scripts/api_reconstruct.py --video clip.mp4 --preview`. Each new run gets its own directory under `outputs/`. For a specific range and output path, use the following command.

```bash
python scripts/api_reconstruct.py --video /path/to/clip.mp4 \
  --frame-start 0 --frame-end 99 --work-dir outputs/clip --preview
```

To reconstruct numbered images, use `--images-dir /path/to/frames --fps 50` with your actual frame rate in place of `--video`. The preview runs on a free localhost port until you press `Ctrl+C`. Omit `--preview` to exit after export. Use `--help` for basic examples and `--help-all` for every option.

**Upgrading an existing script?** Visual review now runs by default in `scripts/api_reconstruct.py` and can add billable requests. Add `--no-visual-review` for the initial solve only. The lower-level `python -m soccer_recon.reconstruction.run_api_reconstruction` continues to require `--work-dir` and enables review only with `--visual-review`. The `--no-reflection` flag skips the conditional physics check of the initial plan. [Resume an interrupted review](VISUAL_REVIEW.md#resume-an-interrupted-api-review) to keep completed windows.

For this 100-frame example, two full correction rounds use four review requests. A round with no changes ends review early. If the last round changes the fit, one read-only pass checks the new render in windows with pose targets, adding up to two requests. All image pages for a window travel together and can increase image token costs. Budget separately for planning, conditional physics checks, detail requests and retries. Check `api_usage.json` for actual calls.

## Parallel execution and timing

The API script uses the GPUs assigned via `CUDA_VISIBLE_DEVICES`. Otherwise it defaults to `cuda:0`. On both the API and Chat preprocessing commands, `--inference-devices auto` uses every visible GPU. Select specific GPUs with `--inference-devices cuda:0,cuda:1` or a single GPU with `--device cuda:0`. Whole inference batches are distributed across devices, then merged in source order before temporal height estimation and tracking. Independent camera fits use an automatic CPU worker budget. Set `--refine-workers 1` for serial fitting.

Each review window can start as soon as its images are ready. Limit simultaneous API calls with `--api-concurrency` (default 12). Choose a value within your provider's limits. The agent can also [process Chat windows as they arrive](VISUAL_REVIEW.md#review-an-initial-reconstruction-in-chat).

To measure a run, pass the API work directory or both the initial and reviewed Chat directories.

```bash
python -m soccer_recon.reconstruction.latency outputs/clip
python -m soccer_recon.reconstruction.latency outputs/chat_clip outputs/chat_clip_reviewed
```

The report reads `latency.jsonl` and any `api_usage.json`. The `wall_s` interval runs from the first recorded start to the last recorded end, including waits between commands. It excludes startup before the first measurement and time spent serving the preview. Stages can overlap. The `measured_union_s` total counts each overlapping interval once. The `model_lower_bound_s` estimate sums the longest call per dependent stage and excludes extra queueing.

## Review walking and running in Chat or API

Both entry points select up to two short sequences per window and additional alert peaks by default. For continuous coverage of specific players, append `--review-actor p7,p12` to the Chat visual review or API command. Repeating `--review-actor` also works. Replace the examples with the initial track IDs and keep the same flags when resuming. Additional tracks can increase the number of image pages and API costs.

Each `gait_sequence_*.jpg` group shows one player at one source frame in five panels. Start with the original footage, then compare the projected skeleton and the broadcast, side and rear WebGL views. Check the support foot, push-off, recovery and arm swing across consecutive frames. Use the side and rear renders to investigate apparent leg crossings. The source footage provides the evidence for any correction. See [gait checks and edits](VISUAL_REVIEW.md#review-walking-running-and-ball-contact) for examples.

## Pipeline stages

| Stage | What the pipeline checks | What to inspect |
| --- | --- | --- |
| Preprocessing | Pitch line centers, static camera distortion (`k1`) and subpixel ball centers in source frames or cached predictions | `refine_summary.method1` in `vlm_pack/pack_meta.json` |
| Visual planning | Four image sheets and `llm_brief.json` per window, indexed by source frame | `vlm_plan.json` or one `vlm_plan_chunk_XX.json` per window |
| Physics checks | Passive motion spanning at least eight frames and 0.36 seconds between the first and last observations. Adjacent bounces are fitted separately. | Rejected fits, ray-based fallback, reprojection errors and suspected false ground contacts |
| Initial plan review | The relevant image sheets and brief for flagged segments. The API can make one extra request. | `vlm_plan_before_review.json` if the plan changed |
| Initial replay | The ball trajectory, SMPL-X poses and kit materials | `web/`, `qa/` and `reconstruct_summary.json` |
| Visual review | Compare visible ball centers, occlusion, player identities, kits, head direction and gait with the updated render. | `review_requests/`, `qa/pose_audit.json`, `qa/gait_audit.json`, `review_run.json`, `review_bundle/` and the final `web/` |

<details>
<summary>Interpret the diagnostics</summary>

**Frame ranges and windows.** Both endpoints count. Planning uses balanced windows of about 4.5 seconds with a one-second overlap. Both preprocessing and the API accept `--max-chunk-s 6 --chunk-overlap-s 1 --fixed-chunks`. At 25 fps, each full window contains 150 frames and advances by 125. The last window ends at the final available frame. Each overlapping frame belongs to one window's core. Replay time starts at zero on the first source frame.

**Calibration and caching.** Static camera calibration uses held-out image regions for validation. White-line root mean square error must improve by at least 3% on both the full and held-out sets. The pipeline checks edge degradation and lens invertibility, keeping the pinhole model when evidence is insufficient. Moving cameras use a pinhole model and optical flow. The API checks the input directory, frame range, frame rate, window settings and camera cache before applying `--reuse-preprocess`. It recomputes outdated calibrations. `--force-refine` takes precedence.

**Ball flight.** For a segment marked `flag_rejected`, inspect `reject_reason` and `ray_fallback`. A segment without a valid physics fit retains a missing value. When reliable contacts bracket documented airborne motion, the two-reference solver fits the path continuously from kick to reception. The viewer hides the ball while it is off screen. Adjust `trust_scale` only for accepted fits. `allow_lateral_spin` limits the weight of the physics estimate without measuring spin rate.

**Ground contact.** When reliable detections predict a height of at least 0.9 m for about 0.32 seconds or longer, check for a ground shadow, successive lower bounces or contact with the receiving player's foot. A high prediction alone triggers review. If the images remain ambiguous, use `uncertain_height_ranges` to release the corresponding `straight` and `ground_roll_ranges` constraints. Those frames use the single-reference height weighting while preserving confirmed touches, bounces and neighboring motion constraints.

**Player poses.** A player ID can have multiple actions. Set `event_frame` for a touch and `start` and `end` for its duration. When the kicking side is clear and the ball is within reach, the solver adjusts the hip, knee and ankle while preserving the support foot and pelvis. Spine adjustments control chest orientation. Use `mesh_trust=1` to preserve the predicted pose and `role` to identify a goalkeeper or referee. Inspect `player_pose_summary[].mesh_stats.pose_events` for affected frame counts, distances from the toe to the ball center and reasons for skipped corrections.

**Gait and posture.** During visual review the [stride solver](../soccer_recon/reconstruction/review_stride.py) detects steady forward movement and applies soft constraints on leg spacing, shoe contact and opposite arm swing. It allows both feet to leave the ground during a run. Recorded contacts and special actions can release ordinary stride constraints. Separate [spine checks](../soccer_recon/reconstruction/review_posture.py) limit extreme twisting between the pelvis and chest while allowing the whole body to turn.

**Checking the render.** Compare the source and rendered head close-ups with the full body. Track anatomical left and right across touches, dives and overlaps, including the preceding and following frames. A small joint error can coexist with a reversed face or a swapped support leg. Check any head tilt, sudden turn or possible limb swap against the footage before editing. The [review guide](VISUAL_REVIEW.md#record-pose-checks-and-corrections) explains when to use `head_orientations` or `silhouette_bounds` and how to report uncertainty.

</details>

## Output files

Paths below are relative to `outputs/clip/` in the API example with visual review enabled. The Chat examples keep the initial and reviewed versions in `outputs/chat_clip/` and `outputs/chat_clip_reviewed/`. With `--no-visual-review`, the API script writes the initial replay directly to the work directory and creates no review records.

| Path | Contents |
| --- | --- |
| `raw_jsons/` | Source frames, which may be symlinks, and per-frame perception and calibration results |
| `vlm_pack/`, `vlm_plan.json` | Image sheets, numeric briefs, window metadata and the merged plan |
| `initial/` | Initial replay, summary and review inputs. Preserve any linked files in the original working directory. |
| `review_requests/`, `review_run.json` | Window inputs, replies, changes per round and review records |
| `qa/pose_fit.json` | Fitting residuals before and after optimization. The `stride` section records how often the solver applied gait and posture constraints. |
| `qa/pose_audit.json` | Pose judgments for the final animation, coverage gaps and unresolved issues. The `pose_audit` field in `review_run.json` summarizes them. |
| `qa/gait_audit.json` | Automated gait alerts and coverage of the final animation. The `gait_audit` field in `review_run.json` summarizes the checks. When available, `qa/qa_gait.jpg` shows a sample page. |
| `reconstruct_summary.json`, `qa/` | Final statistics and comparison images |
| `web/` | Reviewed replay, tracks and camera parameters |
| `review_bundle/`, `prediction_lock.sha256` | Reproduction bundle and checksums of the locked outputs |
| `api_usage.json` | Request log and usage reported by the provider |

## Verification and tests

- Check the [final pose status](VISUAL_REVIEW.md#check-the-final-poses) and the affected frames. Review covers selected players. A `passed` result applies to the displayed targets and cannot establish the accuracy of every player in 3D.
- Inspect [gait coverage](VISUAL_REVIEW.md#check-gait-coverage) and compare flagged intervals against the source sequence. Report missing views and uninspected alerts separately from confirmed motion errors.
- Compare the start of each window with the original frames and replay time. Inspect `qa/qa_verify.jpg`, `qa/qa_pose_mesh.jpg` and depth warnings in the viewer. The final summary reports depth warnings, median reprojection error and observation counts. The initial summary includes rejected fits, flight fallbacks and ground-contact conflicts. A small 2D reprojection error alone cannot establish 3D accuracy.
- Lock predictions before checking ground truth. Match valid in-frame annotations by absolute frame ID and report coverage, paired frame counts and any later exclusions. Filter off-screen extrapolations using the status in `web/tracks.csv` or `ballVisible` in `web/data.json`. The bottom of a player box is a proxy for location. Joint accuracy requires independent pose annotations.
- Use `--export-offline-html` to generate `web/offline_replay.html`. The reviewed GLB is stored separately at `web/scene.glb`. Use `--no-glb` to skip it. Video export with `--render-videos` requires FFmpeg. The viewer and broadcast-view video use calibrated lens distortion. A standard glTF camera uses pinhole projection. See the [rendering guide](BLENDER_RENDERING.md) for export options.

Run the regression tests in the project environment. Browser tests require Playwright and Chromium. The `-rs` flag prints the reason for each skipped test.

```bash
python -m pip install -e ".[dev]"
python -m playwright install chromium
python -m pytest -q -rs tests/
```
