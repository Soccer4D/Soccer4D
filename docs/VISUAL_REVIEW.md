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
  --review-base outputs/chat_clip --work-dir outputs/chat_clip_reviewed
```

To overlap capture with Chat, run the command in the background with `--wait-for-replies 1200`. When a window has a `ready.json` file, the agent can inspect its prompts and all images in the listed order. Write each answer to a temporary file in the same directory, then rename it to `reply.json`. The runner waits up to 1,200 seconds per batch and continues when all replies arrive. After a timeout, resume using the same settings. Keep only one runner per output directory.

If `outputs/chat_clip_reviewed/review_requests/pending.json` exists, the runner is waiting for the agent. Follow [step 5 of the workspace Skill](../.agents/skills/soccer-3d-reconstruction/SKILL.md#5-compare-the-replay-to-the-source-and-refine-it) for each pending window.

1. Read `system.txt`, `prompt.txt` and `brief.json` in the request directory. Inspect `comparison.jpg`, `pose.jpg`, `ball.jpg`, `actors.jpg` and **every** `pose_sequence_*.jpg` and `gait_sequence_*.jpg` page.
2. Write `reply.json` at the listed path. Include [`pose_checks`](#record-pose-checks-and-corrections) whenever the brief lists pose targets, even when no changes are needed. Only use `{}` after inspecting a window with no targets and no edits.
3. Rerun the same command after each batch. Keep the initial reconstruction, output directory and review settings unchanged, including any [`--review-actor` flags](#review-walking-running-and-ball-contact). Answer any detail requests and [final verification](#check-the-final-poses). Once the pending list disappears, inspect `review_run.json`, `qa/pose_audit.json`, `qa/gait_audit.json` and the final images. Check for `prediction_lock.sha256`.

## Resume an interrupted API review

[Configure the vision model](GUIDE.md#configure-a-vision-model) first. Use the following command only if the [API reconstruction example](GUIDE.md#run-an-api-reconstruction) already created `outputs/clip/initial/` and reached visual review. For a new run, use the example with `--video`. Visual review is enabled by default. The selected service receives images and may charge for requests.

```bash
python scripts/api_reconstruct.py --review-base outputs/clip/initial --work-dir outputs/clip
```

Omit `--video`, `--images-dir` and `--raw-dir` when resuming. Reuse the original model profile, window size, round count, fitting steps and export options. If you have a standalone initial reconstruction, point `--review-base` to it and choose a new `--work-dir`. A locked result directory cannot serve as the output of a new run.

The checkpoint in `review_requests/config.json` records the inputs, settings, `review_actors` and `pose_review_version`. Repeat any `--review-actor` flags used on the original run. Use a fresh directory if the tracks, settings, review protocol or prompts have changed. Keep earlier replies with the run that produced them.

### Choose a correction limit

Both entry points check player identity, head direction, left and right limbs, support feet, ball position, contacts and occlusion together. Each correction combines the observations from all windows in one fit.

- With `--review-rounds 1`, the next inspection of the updated render is read-only. Remaining errors and uncertainties stay in the audit.
- With `--review-rounds 2` (default), the next inspection can supply additional evidence. A second fit runs only if the fitting inputs changed. Adding general notes alone leaves the fit unchanged. If a second fit runs, a final read-only inspection checks its result.

### Estimate API usage

Each review window uses one request per correction round. The request includes the same four overview sheets and all pose and gait pages available in Chat. Longer sequences and more players can increase image token costs. The defaults allow up to 60 frames per window, two correction rounds and 260 fitting steps per changed round. For 100 frames, two full rounds use four regular review requests. If the last round changes the fit, final verification can add up to two requests. A round that leaves the solution unchanged ends review early.

Budget separately for initial planning, the conditional physics check, requested detail windows and retries. Each invalid review reply can trigger one format retry. See `review_run.json` for the actual rounds and `api_usage.json` under `api_calls` for the calls. The `mock` profile exercises the workflow offline and supplies no visual judgments.

## What to check in each round

1. Compare the source footage, predicted skeletons and WebGL renders from the broadcast camera. Ball crops cover every frame. Full-frame comparisons start with up to eight frames per window. The runner adds frames for players who appear briefly and would otherwise be missed.
2. Use source frame numbers and the initial player IDs to record visible ball centers, body parts involved in contact, occlusion order, player identities and team assignments. Estimate an occluded ball's position from velocities before and after the gap, contacts, gravity and rebounds. Mark estimates explicitly. Distinguish the ball leaving the frame from a camera cut.
3. Map the predicted mesh rotations to the same skeleton. Keep bone lengths fixed while adjusting poses to visible joints, silhouettes, ground contact and ball contact. Correct kits and identities using evidence from this clip. Keep frame numbers, colors and action decisions in the clip's own records.
4. Merge the evidence across windows and fit from the same initial reconstruction. In the next round, inspect the revised renders and add, revise or withdraw judgments.

### Follow the selected players frame by frame

Read `pose_sequence_01.jpg` and subsequent pages in order, left to right across each row. A page holds up to 30 player–frame pairs. Each group shows the source, the projected skeleton and the WebGL render in the same crop. The head close-ups show the source above the render. In `brief.json`, `pose_sequence` lists the page, frame, initial player ID, `crop` and `head_crop`. Both crops use `[x, y, width, height]` in original pixels.

The runner selects a player for each frame where possible. It can show several players around a touch, save or overlap, follow an action across window boundaries and revisit earlier edits or unresolved checks. `pose_targets` groups the displayed frames by player and shot within each window. Its `attention` entries point to frames worth inspecting. A large head tilt, abrupt head or neck rotation, or possible left/right swap calls for a closer look. Confirm it against the footage before changing anything.

- Compare the hairline, ears, nose and chin with the shoulder line over adjacent frames. Look for a profile turning away or a head tilted down in only the render. Running direction and ball position alone cannot establish head direction or eye gaze.
- Yellow marks the player's anatomical left and blue the right. Track sleeves, boots and knees from before contact through the follow-through. Check the planted foot, swinging leg, chest direction and which arm passes behind the torso. Re-establish identity after a cut or gap.
- Where available, `yaw`, `elevation` and `roll` describe the current rendered head in world degrees. `screen_right_yaw` gives the pitch-plane azimuth of camera right. `relative_yaw` subtracts that azimuth from yaw and wraps to `[-180, 180)`. Use these estimates to interpret the image. Blurred or hidden features can still leave the orientation uncertain.

### Review walking, running and ball contact

For continuous comparisons of specific players, add `--review-actor p7,p12` to either entry point when starting a visual review. Replace the example IDs with the original tracks from the initial `web/data.json`. After an identity link, use `sourceId` to find the original track. Jersey numbers and playback IDs can differ from those IDs. Without explicit tracks the runner selects up to two short sequences per window plus priority alert peaks. Both modes revisit previous gait edits.

Read `gait_sequence_01.jpg` and subsequent pages left to right, then top to bottom. Each page holds up to 20 groups of five panels. Each group compares one player in one frame. Only the original footage provides independent evidence. Both additional camera views show the fitted model.

| Panel | What to check |
| --- | --- |
| Source | Use nearby grass and field markings to account for camera movement. Watch the shoe and pelvis for weight transfer, heel rise, push-off, flight and recovery. |
| Projected skeleton | Follow the anatomical left and right knees, ankles, toes and wrists across the transition. |
| Broadcast render | Compare timing, silhouettes and occlusion against the same source crop. |
| Side render | Check knee lift, heel recovery and the relationship between the forward knee and the opposite arm. |
| Rear render | Check ankle spacing, toe direction and possible intersections when the legs overlap in the broadcast view. |

Use `brief.gait_views` to locate each player and frame. Inspect both sides of the peaks in `brief.gait_alerts` against the source at normal speed and frame by frame. Allow for side steps, marking, changes of direction and intentional crossovers. Check support, strike, follow-through and the return to running separately. Mark hidden or ambiguous parts `uncertain`. Keep measured joint centers in `pose_review.annotations` and ball contacts in `evidence.contacts`.

Use optional `pose_review.gait` rows to correct motion over an inclusive source interval. Each frame must have an original-camera comparison for the same initial track. Split at cuts, missing frames, identity changes and window boundaries. Cite specific source evidence in `note`.

| `mode` | When to use it | Affected parts in `pose_checks` |
| --- | --- | --- |
| `stride` | Ordinary straight walking or running | Legs |
| `plant` | The specified foot supports the player | Legs |
| `swing` | The specified foot is visibly off the ground | Legs |
| `free` | Release ordinary gait constraints during a kick, turn, dive or fall | Arms and legs |
| `free_arms` | Release arm swing while a moving player signals or celebrates | Arms |

Only `plant` and `swing` take a `side` of `left` or `right`, from the player's perspective. A foot cannot be in both modes in one frame. A confirmed supporting foot can be marked during a kick. Keep `stride` and `free` intervals separate for the same player.

This reply assumes a single target `p7` at frame 25. At frames 23–25 the source shows the right shoe planted and the left knee moving forward, but the rendered right shoe slides.

```json
{
  "pose_checks": [
    {
      "frame_id": 25, "id": "p7",
      "head": "ok", "torso": "ok", "arms": "uncertain", "legs": "fix", "occlusion": "ok",
      "note": "At 23–25 the right shoe stays beside the line as the pelvis advances. The render slides forward. The far wrist is hidden at 25."
    }
  ],
  "pose_review": {
    "gait": [
      {"id":"p7","start":23,"end":25,"mode":"plant","side":"right","note":"23–25 right boot holds the same spot beside the line."},
      {"id":"p7","start":23,"end":25,"mode":"swing","side":"left","note":"23–25 left boot lifts clear of the grass as the knee advances."}
    ]
  }
}
```

To replace a range, mode or side, withdraw the full original key from `previous` in the same reply. For example, `"remove":{"gait":[[23,25,"p7","plant","right"]]}` withdraws the first row above. Use `[start,end,id,mode]` for modes without a side. Editing only the note or splitting an unchanged interval does not count as a correction.

## Record pose checks and corrections

When `brief.json` contains `pose_targets`, include a top-level `pose_checks` array in every reply, including detail and final windows. Inspect the full displayed interval from `start` to `end`. Copy the representative `frame_id` and initial `id` exactly once per target. Give separate judgments for `head`, `torso`, `arms`, `legs` and `occlusion`. Use `ok` when the source supports the render, `fix` for a visible error and `uncertain` when the evidence is insufficient. In `note`, cite frames and describe what is visible or hidden.

During correction rounds, each `fix` needs a change or withdrawal for the same player, body part and interval. To see a transition first, request `detail_frames` including a frame in that interval. The detail reply cannot request more images. For a head-direction error, change `pose_review.head_orientations`. Moving the projected head center alone leaves its rotation undetermined.

This illustrative correction assumes a single target `p7` at frame 25, visible throughout frames 20–30. Use the actual target keys, source measurements and camera orientation for your own clip.

```json
{
  "pose_checks": [
    {
      "frame_id": 25, "id": "p7",
      "head": "fix", "torso": "ok", "arms": "uncertain", "legs": "ok", "occlusion": "ok",
      "note": "At 20–30 the chin rises above the shoulder line while the render keeps it down. The right boot stays planted. The far wrist is hidden at 25."
    }
  ],
  "pose_review": {
    "head_orientations": [
      {
        "id": "p7", "keyframes": [[20, -42, -12, 1], [25, -40, -8, 1], [30, -36, -5, 0]],
        "note": "The right-facing profile turns slightly and lifts through frame 30."
      }
    ],
    "silhouette_bounds": [
      {
        "frame_id": 25, "id": "p7", "joint": "head",
        "xyxy_px": [397, 252, 412, 261], "local_offset_m": [0, 0.16, 0.01],
        "note": "The top of the hair is visible against the pitch."
      }
    ]
  }
}
```

- Each head track needs at least two strictly increasing `[frame_id, yaw, elevation, roll]` keyframes shown in the current window. Yaw runs from pitch +X toward +Y, elevation is positive upward, and roll follows the right-hand rule around the forward axis. Yaw and roll range from −180° to 180° and elevation from −90° to 90°. Keep one continuous source identity across the interval. Split at camera cuts, gaps and identity changes. Avoid overlapping tracks for the same player in one reply.
- Prefer `pose_review.annotations` for visible joint centers. Use `silhouette_bounds` when only a region is clear. Give `xyxy_px` as left, top, right and bottom in native pixels with positive width and height. `local_offset_m` defaults to the joint center. Copy any nonzero value exactly from `brief.silhouette_offsets` for that joint. Use the optional `behind_pelvis_m` preset of `0.1` only for a visibly occluded far-side elbow or wrist and explain it in `note`. The preset is a soft depth constraint.

See the [reply format](../.agents/skills/soccer-3d-reconstruction/visual-review.md), [prompts and validation](../soccer_recon/reconstruction/review_schema.py), [pose checks](../soccer_recon/reconstruction/review_actions.py), [comparison images](../soccer_recon/reconstruction/review_images.py), [review runner](../soccer_recon/reconstruction/run_visual_review.py) and [solver](../soccer_recon/reconstruction/visual_review.py).

## Check the final poses

If the last correction round changes the fit, the runner requests at most one additional read-only pass, `round_final`. Only windows with pose targets receive requests. Compare the newly rendered animation against the source and return **only** an object containing `pose_checks`. Report any remaining `fix` or `uncertain` without edits or detail requests. An unchanged round already inspected the final motion.

Check `qa/pose_audit.json` for the individual `checks` and `review_run.json` for the `pose_audit` summary. The status describes visual review of the selected players.

| Status | Interpretation |
| --- | --- |
| `passed` | The checks support the displayed motion and there are no recorded coverage gaps. |
| `uncertain` | At least one check lacks evidence, with no reported error or coverage gap. |
| `needs_review` | A check still needs a fix or a frame or target is missing. |
| `not_reviewed` | The run used a mock reviewer or collected no judgments and found no coverage gaps. |

`visible_frames` counts frames with an initial player box, `presented_frames` counts unique frames in the sequence pages and `actor_frames` counts distinct frame and player pairs. Inspect `missing_frames`, `missing_targets`, `needs_fix` and `uncertain`. `verification_windows` counts the extra read-only windows. When there are judgments, `animation_sha256` identifies the reviewed motion. A covered frame can still contain other players who were never selected. Low joint reprojection error alone cannot verify head direction, body orientation or limb identity.

### Check gait coverage

Each round writes `gait_audit.json` alongside its window directories. Inspect `qa/gait_audit.json` for the final animation and `review_run.json` for the `gait_audit` summary. The automated checks flag intervals for visual inspection. They cannot establish that a player moved incorrectly. When available, `qa/qa_gait.jpg` shows one sample page. Use the final round's full sequence pages for the other frames.

- In `summary.by_kind`, `eligible` and `flagged` count player–frame pairs for each check. `intervals` counts uninterrupted stretches. Check `warnings`, `summary.interpolated`, `summary.conflicting_ids` and `summary.mesh_checked` for skipped observations or incomplete mesh checks.
- In `coverage`, compare `total_alerts`, `alerts_in_briefs` and `peaks_with_five_views`. Some alerts may lack side and rear views or fall outside the brief. For explicitly requested tracks, subtract the number of entries in `missing_requested_views` from `requested_samples` to find how many requested comparisons were shown. `five_view_samples` counts all selected comparisons.
- In the separate `qa/pose_fit.json` file, `stride.straight_samples` and `stride.arm_samples` count player–frame pairs subject to stride and arm constraints. `plant_feet` and `swing_feet` count individual feet across frames. `torso_resets` counts samples where the solver adjusted a suspect spine rotation before fitting. Verify the motion visually before reporting errors.
- Report gaps and unresolved intervals by player and source frame. Missing requested views in `brief.unshown_gait` contribute to `missing_targets` in the pose audit. Keep confirmed errors separate from uninspected peaks. Respect the original correction limit across resumes.

To inspect a saved replay without refitting it or requesting model judgments, use the initial and reviewed directories plus a fresh output directory. Substitute actual source track IDs and frame numbers. The command writes comparison pages and a gait report in the new directory. It leaves the saved audits unchanged.

```bash
python -m soccer_recon.reconstruction.review_images \
  outputs/chat_clip outputs/chat_clip_reviewed outputs/gait_inspection \
  --gait --actor-ids p7 p12 --frame-ids 21 22 23 24 25 26 27
```

For the API example, use `outputs/clip/initial` and `outputs/clip` as the first two arguments. See the [gait checks](../soccer_recon/reconstruction/review_gait.py) and [side and rear rendering](../soccer_recon/reconstruction/review_multiview.py) for details.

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
- Frozen replay restores any saved pose and gait audits. Older bundles may lack these records. A checksum match cannot substitute for visual verification. Start a new review from the initial reconstruction if you need fresh judgments.
- For the API entry point, replace `outputs/replay/web` below with `outputs/replay_api/web`. Open the [local preview](http://127.0.0.1:8739/) on the host running the command and press `Ctrl+C` to stop the server. On a remote machine, forward the port or add `--export-offline-html` during reproduction and download `web/offline_replay.html`. Save the GLB separately.

```bash
python -m http.server 8739 --bind 127.0.0.1 --directory outputs/replay/web
```

## Refit the motion or update the pitch

Add one of these mutually exclusive options to a reproduction command and choose a new `--work-dir`.

- `--refit-review` reuses saved judgments to fit the player motion and ball trajectory again. It requires the project's SMPL-X assets and defaults to `cuda:0`. Numerical results may change. The runner moves any saved pose and gait audits and comparison images into `qa/prior/`. The new fit still needs visual verification. This option also updates the pitch for bundles with legacy advertising boards.
- `--refresh-pitch` preserves the fitted motion and trajectory. It requires the saved solution, matching source frames, Playwright and Chromium with WebGL2. The runner skips the old hashes for the changed files `web/data.json`, `web/scene.glb` and `web/pitch_rgb.jpg`, verifies the remaining reference files and writes a new bundle. Reproduce that bundle exactly to verify the updated files.

The updated pitch uses grass pixels aligned with the pitch plane. Nearby turf fills occlusions and painted lines. The renderer draws the markings, goals and nets. Inspect the turf edges in `comparison.jpg` for stationary player silhouettes, duplicate lines or leftover graphics. Exact reproduction of a legacy bundle can retain the original GLB geometry to match its checksum.

## Save and transfer a review

- A completed review creates `review_bundle/` by default. Use `--freeze-review` to choose another location. Keep the code revision and original frames. For video input, preserve the decoded frames in `raw_jsons/`. Re-encoded images and compressed preview frames will fail the hash checks. When moving an image directory, keep any symbolic link targets accessible.
- `review_requests/` contains the materials and replies for each window, `qa/` contains the final review images and `web/visual_review.json` holds the final evidence. Run `sha256sum -c prediction_lock.sha256` in the completed review directory to verify the locked files.
- A new visual review requires Playwright, Chromium and WebGL2. To point to custom installations, set `SOCCER_PLAYWRIGHT_NODE`, `SOCCER_PLAYWRIGHT_PACKAGE` and `SOCCER_CHROMIUM_EXECUTABLE`.
