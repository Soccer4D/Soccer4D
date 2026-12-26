# Training data and evaluation inputs

To reconstruct a new video, follow the [model and asset instructions](../README.md#2-download-the-reconstruction-assets). To play the four public examples, open the [interactive demo](https://soccer4d.github.io/#interactive-examples). Both workflows run without training datasets.

## Optional training data

Obtain the datasets and annotations from their providers and keep them outside Git. Run commands from the repository root. The [training indexer](../soccer_recon/perception/data/prepare_index.py) reads all three datasets below and requires additional derived labels.

| Source | Directory | Expected input |
| --- | --- | --- |
| [ISSIA-Soccer](https://pspagnolo.jimdofree.com/download/) | `data/issia_soccer/` | Six camera videos in `original/videos` and ViPER XGTF labels in `original/annotations` |
| [SoccerNet v3](https://www.soccer-net.org/data) | `data/soccernet_v3/` | League, season and match directories containing images and `Labels-v3.json` |
| [WorldPose](https://eth-ait.github.io/WorldPoseDataset/) | `data/worldpose/data/worldpose_full_20261013/` | `split_assignment.json`, `splits/training_supervised.txt`, `frames/<clip>/` and `annotations/<clip>/` |

WorldPose requires a data request and a separate agreement for the footage. Follow SoccerNet’s access instructions for protected content. Download the original ISSIA-Soccer videos and ViPER annotations from the [ISSIA-CNR download page](https://pspagnolo.jimdofree.com/download/).

The earlier nested ISSIA and SoccerNet layouts are also recognized. Set `SOCCER4D_WORLDPOSE_ROOT` to use the same custom WorldPose directory for pseudo-labeling, indexing, training, evaluation and the perception test. Root flags on each command override its defaults.

## Pseudo-label generation (`pseudo_label_pipeline`)

The project does not redistribute derived pseudo-labels, but provides the complete multi-GPU pipeline under [`soccer_recon/perception/pseudo_label_pipeline/`](../soccer_recon/perception/pseudo_label_pipeline/) to reproduce all inputs consumed by `prepare_index`:

- **Teacher models and repositories:**
  - **Ultralytics YOLO checkpoints (`.pt` only; `ultralytics` is installed via `pip`):**
    - [SoccerNet-v3D v1.0.0](https://github.com/mguti97/SoccerNet-v3D/releases/tag/v1.0.0) ball detectors: `weights/yolo-sn-ball-opt.pt` and `weights/yolo-issia-ball-opt.pt`.
    - COCO-pretrained [YOLO11x](https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11x.pt): `weights/yolo11x.pt` (used for transfer learning and optional `--mode self` Scheme-A referee gating).
  - **SoccerMaster (repo + weights; not packaged on PyPI):**
    - Clone [SoccerMaster](https://github.com/haolinyang-hlyang/SoccerMaster) to `third_party/SoccerMaster` (or set `SOCCER4D_SOCCERMASTER_ROOT` / `--soccermaster-repo`) so the pipeline can import `MultiTaskingModel` and `configs/pretrain.yaml`.
    - Place the checkpoint from [xleprime/SoccerMaster](https://huggingface.co/xleprime/SoccerMaster) under `weights/soccermaster/` (or `SOCCER4D_SOCCERMASTER_CKPT_DIR` / `--soccermaster-ckpt-dir`). If `weights/siglip2-large-patch16-512` is absent, a config-only SigLIP2 directory is generated automatically.

```bash
# 1. Project WorldPose SMPL-X 3D annotations to 2D GT boxes
#    -> outputs/player_detection_eval/worldpose_gt_boxes_all.json
python -m soccer_recon.perception.pseudo_label_pipeline.precompute_worldpose_gt

# 2. Verify ISSIA-Soccer horizontal flip and video-to-XGTF frame offsets
#    -> outputs/player_detection_eval/issia_alignment.json
python -m soccer_recon.perception.pseudo_label_pipeline.verify_issia_alignment

# 3. Generate harmonized pseudo-labels under outputs/pseudo_labels/
#    (issia_soccer/cam1..6.jsonl.gz, soccernet_v3/{train,valid,test}.jsonl.gz,
#     worldpose/{training,validation,test}/<clip>.jsonl.gz)
python -m soccer_recon.perception.pseudo_label_pipeline.run_pseudo_labels --mode verify
python -m soccer_recon.perception.pseudo_label_pipeline.run_pseudo_labels --mode public --num-gpus 8
python -m soccer_recon.perception.pseudo_label_pipeline.run_pseudo_labels --mode summarize

# Optional: build a random visual inspection bundle under outputs/pseudo_labels_viz/
python -m soccer_recon.perception.pseudo_label_pipeline.build_viz_webapp
```

To run one public dataset at a time, use `--mode public-issia`, `--mode public-snv3`, or `--mode public-wp`. Use `--mode self` only if you have a prepared local dataset under `data/self/segments/`.

## Indexing and Stage 1 training

Inspect available options before preparing the index or starting a training run.

```bash
python -m soccer_recon.perception.pseudo_label_pipeline.run_pseudo_labels --help
python -m soccer_recon.perception.data.prepare_index --help
python -m soccer_recon.perception.train --help
python -m soccer_recon.perception.ball_height_cache --help
python -m soccer_recon.perception.train_ball_height --help
```

The default index directory is `outputs/data_index/`. For transfer learning, supply `--pretrained-yolo11x` with a compatible training checkpoint. Without it the trainer warns before random initialization. The optional real-data test in `scripts/verify_perception.py` requires WorldPose annotations and an appropriate device.

## Ball height training

The [feature cache builder](../soccer_recon/perception/ball_height_cache.py) needs a training checkpoint. The published unified checkpoint (`weights/soccer_yolo_unified.pt`) is for inference. For ISSIA-Soccer, download `ISSIA-3D.csv` and `issia_calibration.json` from [SoccerNet-v3D v1.0.0](https://github.com/mguti97/SoccerNet-v3D/releases/tag/v1.0.0) and place them beside the `original/` directory under `data/issia_soccer/`. Use the same checkpoint and cache directory for feature extraction and training.

```bash
CKPT=/path/to/training.pt
CACHE=outputs/cache/ball_height/issia_soccer
python -m soccer_recon.perception.ball_height_cache --dataset issia_soccer --checkpoint "$CKPT" --cache-root "$CACHE"
python -m soccer_recon.perception.train_ball_height --dataset issia_soccer --checkpoint "$CKPT" --cache-root "$CACHE"
```

The separate `--dataset self` workflow assumes a prepared local dataset. It reads frames and `index.jsonl` under `data/self/segments/`, plus per-split `v2/cache/` and `v3/quality/` files under `data/self/ball_height/`. Override these roots with `--self-seg-root` and `--ref-yoloh-root` when building the cache. Before batch updates to local segment annotations, run `python -m soccer_recon.perception.backup_segments_jsons` and check the backup manifest.

## Distribution boundaries

Keep full broadcasts, training data, private annotations, caches and credentials out of the source archive. Review the separate terms for each dataset, model, face texture, broadcast and derivative mesh before redistributing any pack. The [MITNC-1.0 license](../LICENSE) covers only original Soccer4D code. See [third-party sources](../third_party/README.md) for the PnLCalib code and ball3d reference terms. PnLCalib uses GPL-2.0-or-later, and the included ball3d license is CC BY-NC-SA 4.0. Keep their terms and notices intact when redistributing those components.
