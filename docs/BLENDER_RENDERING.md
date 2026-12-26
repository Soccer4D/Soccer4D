# Multi-Style Rendering Guide (WebGL2, Blender v1 & Cinema v2.2 Raytracing)

Use the reviewed `web/` directory from your reconstruction. WebGL can record it directly. Blender Standard (`v1`) and Blender Cinematic (`raytrace`) need an additional UV mesh and player textures. Prepare them once on a copy of the replay. Both renderers reuse the reconstructed player motion, ball trajectory and camera data.

## Prerequisites

Run the following commands from the repository root in the [reconstruction environment](../README.md#1-install-the-environment). Replace `outputs/clip/web` with your reviewed directory. Both MP4 exporters require FFmpeg with the `libx264` encoder on your `PATH`.

- **WebGL** uses Playwright and a Chromium build with WebGL2. The README installation includes the Python `review` extra and `python -m playwright install chromium`.
- **Blender** uses Blender 4.2 and Cycles. The examples select NVIDIA GPU 0. [Build the basic player](ASSETS.md#player-appearance) before preparing a replay. Portraits and jersey photos are optional.
- **Stadium textures** are available from the [download instructions](ASSETS.md#stadium-textures). Blender Cinematic reads `assets/stadium/wc2022_crowd_stands.png` for both themes.

## CLI Usage

### Record WebGL

```bash
python scripts/render_webgl.py --web-dir outputs/clip/web --out-mp4 outputs/clip/replay.mp4
```

### Prepare the Blender input

Set `BLENDER_BIN` to the executable path, or omit the export if `blender` is already on your `PATH`. Choose a fresh destination for the copy. The upgrade writes new appearance files in place.

```bash
export BLENDER_BIN=/path/to/blender
python -c "import shutil; shutil.copytree('outputs/clip/web', 'outputs/presentation/web')"
python scripts/upgrade_appearance.py --web-dir outputs/presentation/web --theme auto
```

If the replay already contains `smplx_uv_mesh.bin`, `player_uv_textures.json` and the referenced `uv_*.jpg` files, you can skip the upgrade and point both commands below at that replay.

### Render Blender Standard and Cinematic

```bash
python scripts/render_blender.py --renderer v1 --web-dir outputs/presentation/web \
  --out-dir outputs/presentation/v1 --out-mp4 outputs/presentation/v1.mp4 --gpus 0

python scripts/render_blender.py --renderer raytrace --web-dir outputs/presentation/web \
  --out-dir outputs/presentation/raytrace --out-mp4 outputs/presentation/raytrace.mp4 --gpus 0
```

For a short test, append `--start-frame 0 --end-frame 10` to either Blender command. This renders the first ten frames. These arguments use zero-based positions in the exported replay and exclude the end index. For multiple GPUs, replace `--gpus 0` with a comma-separated list of available IDs such as `--gpus 0,1`. Worker logs are in the `logs/` subdirectory of each output directory.

On the first run, Cycles may spend several minutes loading or compiling GPU kernels before writing the first frame. If the worker log shows `Loading render kernels`, allow time for compilation and check that the user cache directory is writable.

## Themes & Lighting Notes

- `--theme auto` selects the stadium from the replay metadata. To override it, use `--theme wc2022` or `--theme ucl25`. For the Champions League theme, install the [optional LED board](ASSETS.md#stadium-textures).
- Both renderers use stadium floodlights. Cinematic adds effects such as motion blur. Pass `--no-motion-blur` to disable it in Cinematic.
- `--camera-mode broadcast` follows the original camera. With `--camera-mode orbit`, the view starts from the broadcast camera and begins its transition after replay index 38.
