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

The earlier nested ISSIA and SoccerNet layouts are also recognized. Set `SOCCER4D_WORLDPOSE_ROOT` to use the same custom WorldPose directory for indexing, training, evaluation and the perception test. Root flags on the indexing command override its defaults.

The project does not distribute the following derived inputs. Downloading the three datasets alone is insufficient to reproduce training.

- Store role and ball pseudo-labels under `outputs/pseudo_labels/` or set `--pseudo-root`. The indexer expects `issia_soccer/cam1.jsonl.gz` through `cam6.jsonl.gz`, `soccernet_v3/{train,valid,test}.jsonl.gz` and `worldpose/{training,validation,test}/<clip>.jsonl.gz`.
- Projected person boxes at `outputs/player_detection_eval/worldpose_gt_boxes_all.json` (override with `--worldpose-gt-all-json`).

Inspect available options before preparing the index or starting a training run.

```bash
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
