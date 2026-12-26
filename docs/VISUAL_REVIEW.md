# Visual review and reproduction

After [reconstructing a clip](GUIDE.md), use the initial reconstruction to review the footage again or a saved review bundle to reproduce a result. Run the commands below from the repository root with the project environment active.

| Goal | Inputs and options | Visual review |
| --- | --- | --- |
| Review an initial reconstruction | `--review-base` and a fresh output directory | The Chat agent or the selected API service inspects the images. |
| Resume an interrupted review | The same initial reconstruction, output directory and review settings | The runner reuses validated replies and continues with the remaining work. |
| Reproduce a result exactly | `--review-bundle` and the original frames or a matching initial reconstruction | No model calls. The runner restores the saved solution and verifies the output. |
| Refit the motion using saved judgments | `--review-bundle` and `--refit-review` | No model calls. Hardware and library versions can affect numerical results. |
| Update the pitch while keeping the motion and trajectory | `--review-bundle` and `--refresh-pitch` | No model calls. The runner exports the scene and regenerates the review images. |

## Review an initial reconstruction in Chat

The [Chat reconstruction example](GUIDE.md#chat-reconstruction) uses frames 0–99 at 25 fps. The runner reads the frame numbers and frame rate from the initial reconstruction. Set `--review-base` to its location and choose a new `--work-dir` for the first review.

```bash
python scripts/visual_review.py \
  --review-base outputs/chat_clip --work-dir outputs/chat_clip_reviewed \
  --review-window 60 --review-rounds 2 --review-steps 260
```

If `outputs/chat_clip_reviewed/review_requests/pending.json` exists, the runner is waiting for the agent. Follow [step 5 of the workspace Skill](../.agents/skills/soccer-3d-reconstruction/SKILL.md#5-compare-the-replay-to-the-source-and-refine-it) for each pending window.

1. Read `system.txt` and `prompt.txt` in the request directory. Inspect `comparison.jpg`, `pose.jpg`, `ball.jpg` and `actors.jpg`.
2. Write `reply.json` in that directory. Return `{}` only after comparing the images and confirming that no changes are needed. To inspect more frames, list their source frame numbers in `detail_frames` and review the additional images.
3. Rerun the same command after each batch. Keep the initial reconstruction, output directory and review settings unchanged. Once the pending list disappears, check for `review_run.json` and `prediction_lock.sha256`, then inspect the final review images.

## Resume an interrupted API review

[Configure the vision model](GUIDE.md#configure-a-vision-model) first. Use the following command only if the [API reconstruction example](GUIDE.md#run-an-api-reconstruction) already created `outputs/clip/initial/` and reached visual review. For a new run, use the example with `--video` and `--visual-review`. The selected service receives images and may charge for requests.

```bash
python scripts/api_reconstruct.py \
  --config configs/vlm_api_config.yaml --model-name example \
  --review-base outputs/clip/initial --work-dir outputs/clip \
  --review-window 60 --review-rounds 2 --review-steps 260
```

Omit `--video`, `--images-dir` and `--raw-dir` when resuming. Reuse the original model profile, window size, round count, fitting steps and export options. If you have a standalone initial reconstruction, point `--review-base` to it and choose a new `--work-dir`. A locked result directory cannot serve as the output of a new run.

The defaults allow up to 60 frames per window and two rounds. For 100 frames, two windows over two full rounds usually produce four standard review requests. Initial planning, conditional physics checks, extra images and format retries count separately. Review can stop early if merging the replies leaves the solution unchanged. See `review_run.json` for the actual rounds and `api_usage.json` for the calls. The `mock` profile tests the local workflow without evaluating a model's visual judgments.

## What to check in each round

1. Compare the source footage, predicted skeletons and WebGL renders from the broadcast camera. Ball crops cover every frame. Full-frame comparisons start with up to eight frames per window. The runner adds frames for players who appear briefly and would otherwise be missed. Request additional frames to inspect specific actions.
2. Use source frame numbers and the initial player IDs to record visible ball centers, body parts involved in contact, occlusion order, player identities and team assignments. Estimate an occluded ball's position from velocities before and after the gap, contacts, gravity and rebounds. Mark estimates explicitly. Distinguish the ball leaving the frame from a camera cut.
3. Map the predicted mesh rotations to the same skeleton. Keep bone lengths fixed while adjusting poses to visible joints, silhouettes, ground contact and ball contact. Correct kits and identities using evidence from this clip. Keep frame numbers, colors and action decisions in the clip's own records.
4. Merge the evidence across windows and fit from the same initial reconstruction. In the next round, inspect the revised renders and add, revise or withdraw judgments. If the final round still changes the fit, inspect the final images and record unresolved issues.

See the [reply format](../.agents/skills/soccer-3d-reconstruction/visual-review.md), [prompts and validation](../soccer_recon/reconstruction/review_schema.py), [comparison images](../soccer_recon/reconstruction/review_images.py), [review runner](../soccer_recon/reconstruction/run_visual_review.py) and [solver](../soccer_recon/reconstruction/visual_review.py).

## Reproduce a saved result exactly

Use the matching code revision, a complete review bundle and either the original frames or the matching initial reconstruction. The repository and public demos do not include the inputs needed for exact reproduction.

Choose either command below. Both use `outputs/clip/review_bundle/` and `outputs/clip/raw_jsons/` from the [API reconstruction example](GUIDE.md#run-an-api-reconstruction). The runner checks frame numbers and SHA-256 hashes, so the original frames must match byte for byte. For the Chat example, use `outputs/chat_clip_reviewed/review_bundle/` and `outputs/chat_clip/raw_jsons/`. For another clip, adjust the range and frame rate or omit `--frame-start`, `--frame-end` and `--fps` to read them from the bundle.

### Chat or command line

> Use the `soccer-3d-reconstruction` Skill with `outputs/clip/review_bundle` and `outputs/clip/raw_jsons` to reproduce the reviewed result exactly for frames 0–99 at 25 fps. Write to a new directory, verify the bundle manifest and start the local web preview.

```bash
python scripts/visual_review.py \
  --review-bundle outputs/clip/review_bundle --images-dir outputs/clip/raw_jsons \
  --frame-start 0 --frame-end 99 --fps 25 --work-dir outputs/replay
```

### API entry point

```bash
python scripts/api_reconstruct.py \
  --review-bundle outputs/clip/review_bundle --images-dir outputs/clip/raw_jsons \
  --frame-start 0 --frame-end 99 --fps 25 --work-dir outputs/replay_api
```

Neither command needs an API key. With `--images-dir`, the runner creates an initial reconstruction in a sibling directory ending in `_initial`. Both paths must be new. To use a matching initial reconstruction directly, replace `--images-dir outputs/clip/raw_jsons` with `--review-base outputs/clip/initial`.

### Verify and preview the result

- In the new directory's `review_run.json`, check that `different_files` is empty and every entry in `checked_files` is true. The checks follow `reference_sha256` in `review_bundle/manifest.json`. If the bundle includes a GLB file, leave the default GLB export enabled to verify it.
- For the API entry point, `api_calls` in `api_usage.json` should be empty. Matching files confirm reproduction. Evaluating 3D accuracy requires a separate assessment.
- For the API entry point, replace `outputs/replay/web` below with `outputs/replay_api/web`. Open the [local preview](http://127.0.0.1:8739/) on the host running the command and press `Ctrl+C` to stop the server. On a remote machine, forward the port or add `--export-offline-html` during reproduction and download `web/offline_replay.html`. Save the GLB separately.

```bash
python -m http.server 8739 --bind 127.0.0.1 --directory outputs/replay/web
```

## Refit the motion or update the pitch

Add one of these mutually exclusive options to a reproduction command and choose a new `--work-dir`.

- `--refit-review` reuses saved judgments to fit the player motion and ball trajectory again. It requires the project's SMPL-X assets and defaults to `cuda:0`. Numerical results may change. It also updates the pitch for bundles with legacy advertising boards.
- `--refresh-pitch` preserves the fitted motion and trajectory. It requires the saved solution, matching source frames, Playwright and Chromium with WebGL2. The runner skips the old hashes for the changed files `web/data.json`, `web/scene.glb` and `web/pitch_rgb.jpg`, verifies the remaining reference files and writes a new bundle. Reproduce that bundle exactly to verify the updated files.

The updated pitch uses grass pixels aligned with the pitch plane. Nearby turf fills occlusions and painted lines. The renderer draws the markings, goals and nets. Inspect the turf edges in `comparison.jpg` for stationary player silhouettes, duplicate lines or leftover graphics. Exact reproduction of a legacy bundle can retain the original GLB geometry to match its checksum.

## Save and transfer a review

- A completed review creates `review_bundle/` by default. Use `--freeze-review` to choose another location. Keep the code revision and original frames. For video input, preserve the decoded frames in `raw_jsons/`. Re-encoded images and compressed preview frames will fail the hash checks. When moving an image directory, keep any symbolic link targets accessible.
- `review_requests/` contains the materials and replies for each window, `qa/` contains the final review images and `web/visual_review.json` holds the final evidence. Run `sha256sum -c prediction_lock.sha256` in the completed review directory to verify the locked files.
- A new visual review requires Playwright, Chromium and WebGL2. To point to custom installations, set `SOCCER_PLAYWRIGHT_NODE`, `SOCCER_PLAYWRIGHT_PACKAGE` and `SOCCER_CHROMIUM_EXECUTABLE`.
