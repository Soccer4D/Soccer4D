# Visual review of an initial replay

Use the original source images and the calibrated camera from the initial build. The reviewer supplies observations for this clip. Keep the source record, original animation and original plan available so that a later comparison can reveal regressions.

## Shared workflow

Use [step 5 of the skill](SKILL.md#5-compare-the-replay-to-the-source-and-refine-it) for a new visual pass. Chat writes the per-window replies requested by the runner. The API sends the same four review sheets, all available `pose_sequence_*.jpg` and `gait_sequence_*.jpg` pages and instructions in one request per window. The runner validates the replies, merges corrections and re-renders before the next round. Use the [reproduction guide](../../../docs/VISUAL_REVIEW.md) to replay a frozen result or resume a review.

## Per-window replies

Read the request's `system.txt`, `prompt.txt` and `brief.json`, then inspect every image. Use `brief.pose_sequence` to locate each player's full-body and head crops. Read pages in order across each row. Compare source, projected joints and actual WebGL. Yellow marks anatomical left and blue marks right. The head pair shows the source above the render. Watch for a change of support foot, hidden arms, reversed torso or a face that points down as the real player looks up. Inspect multiple players across contacts and saves, including adjacent windows. Treat `attention` flags as prompts for inspection.

For each `brief.pose_targets` entry, follow the player across the entire displayed interval. Copy its `frame_id` and `id` into exactly one top-level `pose_checks` entry. Set `head`, `torso`, `arms`, `legs` and `occlusion` individually to `ok`, `fix` or `uncertain` and cite the relevant frames and visible evidence in `note`. Mark hidden or ambiguous features `uncertain`. Use `{}` only for inspected windows with no targets and no edits. See the [worked example](../../../docs/VISUAL_REVIEW.md#record-pose-checks-and-corrections).

Every `fix` in a correction round must change or withdraw relevant evidence for that player, part and interval. If more context is needed, request `detail_frames` including a frame in the interval and nearby transitions. Answer the detail window with its own `pose_checks` and no further detail request.

| Problem | Correction |
| --- | --- |
| Head direction | Change `pose_review.head_orientations`. A head-center pixel alone cannot fix rotation. |
| Torso, arms or legs | Use `pose_review.annotations` for visible joint centers or `pose_review.silhouette_bounds` for a bounded region. Match the affected part, such as a shoulder or hip for torso orientation, an elbow for arm motion or an ankle for foot placement. |
| Foot support, leg recovery or arm swing | Use [`pose_review.gait`](#review-locomotion) for supported intervals. A correction must change the constraints on the affected part. Editing the note alone has no effect. |
| Occlusion | Correct the relevant silhouette bound or `evidence.occlusion_order` for the ball and player. |

**Head orientation.** Supply `id`, `note` and at least two increasing `keyframes` of `[frame_id, yaw, elevation, roll]`. Use world degrees. Yaw runs from pitch +X toward +Y within ±180°, elevation points up within ±90°, and roll follows the right-hand rule about the face direction within ±180°. Compare the estimated angles with `screen_right_yaw` and the source profile. `relative_yaw` is the difference between world yaw and screen-right yaw wrapped to `[-180, 180)`. Never infer eye gaze. Use shown keyframes within the current window and a continuous source track. Split at cuts, gaps and identity changes. Avoid overlapping tracks for one player in a reply. Later patches update supplied anchors and retain other anchors. To withdraw a whole track, use `remove.head_orientations` with `[start, end, id]` entries from the prior track.

**Silhouette bounds.** Supply `frame_id`, `id`, `joint`, `note` and a positive-area `xyxy_px` rectangle in source pixels. Omit `local_offset_m` for the joint center or copy an exact offset from `brief.silhouette_offsets` for that joint. Only use `behind_pelvis_m: 0.1` when a far-side elbow or wrist is visibly behind the torso. Explain the occlusion in the note and treat the preset as a soft constraint. To undo a bound, use `remove.silhouette_bounds` with `[frame_id, id, joint]` or `[frame_id, id, joint, local_offset_m]` entries.

**Final verification.** If the last correction changes the fit, inspect `round_final` for windows with targets. Return an object containing only `pose_checks`. Report remaining `fix` and `uncertain` values without edits or detail requests. Inspect `qa/pose_audit.json` for coverage and judgments, and `review_run.json` for the `pose_audit` summary. Report `passed`, `uncertain`, `needs_review` or `not_reviewed` as recorded. See the [status definitions](../../../docs/VISUAL_REVIEW.md#check-the-final-poses).

## Review locomotion

1. Follow requested players by listing their initial tracks, such as `--review-actor p7,p12`. Read every `gait_sequence_*.jpg` in page order, left to right and top to bottom. Each group shows the same player and frame in five panels. Compare the source crop, projected skeleton, original-camera WebGL render, side view and rear view. Only the source is independent visual evidence.
2. Watch the source at normal speed and frame by frame. Use field markings and grass texture to account for camera motion. Follow the pelvis over the planted shoe, then check heel rise, push-off, any flight, knee lift and recovery. Watch for foot sliding, twisted toes, sideways shin motion, crossed ankles, leg intersections and persistent same-side arm drive. Allow natural crossovers, side steps, backpedaling, braking and turns. During marking and tackles, check stance width, knee bend, trunk lean and blocking arms relative to the opponent.
3. Compare `brief.gait_alerts` with `brief.gait_views`. Check frames before and after each peak and both ends of each edit. Confirm a suspected collision from other angles. Record the frame range, anatomical side and source evidence in `pose_checks`. Mark obscured parts `uncertain`. Use visible knee, ankle, toe and wrist positions for joint annotations. Record ball contacts separately.
4. For an optional `pose_review.gait` row give `id`, inclusive `start` and `end`, `mode` and a specific `note`. Use `stride` for ordinary straight walking or running, `plant` for a supporting foot and `swing` for a foot visibly off the ground. Only `plant` and `swing` require `side` of `left` or `right`. Use `free` for a kick, turn, dive or fall and `free_arms` when the running player signals or celebrates. A confirmed support foot can still be marked during a kick. See the [gait example and removal keys](../../../docs/VISUAL_REVIEW.md#review-walking-running-and-ball-contact).
5. Require a source comparison at every frame of the interval. Split at cuts, gaps, identity changes and window boundaries. Never extrapolate a rhythm through hidden frames. Inspect the final render and [gait coverage](../../../docs/VISUAL_REVIEW.md#check-gait-coverage). Report missing views and alerts outside the inspected frames. Do not start another fit to clear an alert.

For a closer read-only inspection, set `W` to the initial build, `V` to its reviewed version, `OUT` to a fresh directory and `ID` to the original track ID. Set `START` and `END` to absolute source frame IDs. This command generates comparisons without adding judgments or changing the locked result.

```bash
"$P" -m soccer_recon.reconstruction.review_images "$W" "$V" "$OUT" \
  --gait --actor-ids "$ID" --frame-ids $(seq "$START" "$END")
```

## Review files

Set `W` to the initial reconstruction, `V` to a different directory for this reviewed version and `P` to the soccer Python executable. All times below are absolute source frame IDs. Use the initial actor IDs and native source pixel coordinates. A joint on the player's right uses the anatomical right even when it appears on the left of the image.

* `$V/evidence.json` contains lists `cuts`, `contacts`, `occlusion_order`, `image_centres`, `uncertain` and `notes`. Each cut is the first frame of the next shot. Contact rows contain frame, actor ID and joint name. Occlusion rows contain first frame, last frame, actor ID and either `front` or `behind` for the ball relative to the actor. Centre rows contain frame, u and v. Uncertain ranges are inclusive pairs. Use empty lists for absent observations.
* Optional evidence includes `unresolved` for rejected observations with an estimated position, `position_priors` for inferred rows containing frame and world x, y, z, `inferred_bounces` for estimated impacts, and `breaks` for other discontinuities in velocity. Document the basis and uncertainty in `notes`. An estimated centre never counts as a pixel measurement. Optional `height_guides` contain first frame, last frame and a relative weight on prior height. Check sensitivity to these weights.
* `$V/team/review.json` contains `assignments` and `links`. An assignment has `id`, `start`, `end`, `kit` and `note`. A link has `from`, `to` and `frame_id` for the first frame of the continuation. Link identities only after inspecting both sides of the interruption. Apply simultaneous reassignments at shot changes. Within a shot the intervening poses will be marked as estimates. Optional reviewed `kit_*.png` files in this folder replace the corresponding textures.
* `$V/pose_review/review.json` contains an `annotations` list and optional `head_orientations`, `silhouette_bounds` and `gait`. Each joint annotation has `id`, `frame_id`, `joints` and `note`. Use visible points, for instance `"joints": {"leftKnee": [u, v]}` with numeric coordinates. See `JOINTS` in [visual_review.py](../../../soccer_recon/reconstruction/visual_review.py) for the template order. Review hard poses and ordinary motion throughout the clip. Skip invisible landmarks.
* For an uninterrupted high pass, optionally supply `$V/flight/review.json` with a `frames` list. Each row has `frame_id`, `xyz`, `uv` and `status`. Use null for missing image coordinates and mark those rows as estimated. For several passes combine their disjoint rows. To recover faint balls, [review_flight.py](../../../soccer_recon/reconstruction/review_flight.py) takes `--input`, `--camera "$W/web/data.json"`, `--images` and `--output`. Its input has two `contacts` with `frame_id` and `xyz`, coarse `image_landmarks` as frame, u, v triples, `accepted_from_visual_review` inclusive ranges, optional `rejected_from_visual_review` keyed by frame, and `notes`. Inspect registered motion crops before accepting measurements. Keep flying balls distinct from boots, signs and specular highlights.

## Fit, inspect and export

The initial build supplies the matching JPEG and perception records in `raw_jsons`, the merged plan, camera, appearance, PBR mesh and animation. Regenerate measurements when changing the initial build or cameras.

```bash
"$P" -m soccer_recon.reconstruction.visual_review "$W" "$V" --stage prepare
"$P" -m soccer_recon.reconstruction.visual_review "$W" "$V" --stage fit
"$P" -m soccer_recon.reconstruction.visual_review "$W" "$V" --stage preview
```

Inspect the rendered preview and revisit the review files within the authorized correction budget. Compare the same camera and crop with the initial build, checking foot placement, airborne poses and support legs. Inspect the source and 3D views with and without overlays. Use `work/solution.npz` for skeleton and ball comparisons. Its `ix` values are indices in the source frame list. The arrays `prev_uv` and `uv` hold old and revised projections.

```bash
"$P" -m soccer_recon.reconstruction.visual_review "$W" "$V" --stage export
```

Use the reviewed web folder for delivery. The replay includes `visual_review.json` with evidence and the initial plan, `reconstruct_summary.json` with counts, CSV tracks, camera and GLB. The standalone HTML embeds the PBR animation and images. The separate GLB uses simplified articulated geometry. Verify the web and offline viewers, output alignment, playback controls, texture availability and any depth ambiguity before reporting completion. The API script enables WebGL comparisons by default. Keep API mock results separate from model evaluations.
