#!/usr/bin/env python3
"""Reconstruct a clip with visual review, keeping the module CLI backward compatible."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


USAGE = "%(prog)s (--video CLIP | --images-dir FRAMES --fps FPS) [options]"
DESCRIPTION = (
    "Reconstruct a short soccer clip. Visual review is ON and sends images to the configured "
    "provider, which may incur charges. Omit frame bounds to use the entire clip."
)


def _runtime_defaults():
    # Apply before importing NumPy or starting worker processes. Respect the caller's limits.
    for key, value in (("OMP_NUM_THREADS", "4"), ("MKL_NUM_THREADS", "4"),
                       ("OPENBLAS_NUM_THREADS", "2"), ("OPENCV_FOR_THREADS_NUM", "1")):
        os.environ.setdefault(key, value)
    shm = Path("/dev/shm")
    if not os.environ.get("TMPDIR") and os.access(shm, os.W_OK | os.X_OK) and shutil.disk_usage(shm).free >= 2**31:
        os.environ["TMPDIR"] = str(shm)


def _parse_args(parser, argv):
    parser.usage = USAGE
    parser.description = DESCRIPTION
    parser.set_defaults(device=None)
    parser.add_argument("--help-all", action="help", help="Show all pipeline options.")
    parser.add_argument("--preview", action="store_true", help="Serve the finished replay on localhost until Ctrl+C.")
    args = parser.parse_args(argv)
    if args.list_models:
        if not args.config.is_file():
            parser.error(f"Missing {args.config}. Copy configs/vlm_api_config.example.yaml first.")
        return args
    if args.device is None:
        args.device = "cuda:0"
        # Use a GPU allocation supplied by the caller or job scheduler. On an
        # unpartitioned shared machine, don't silently claim every other GPU.
        if args.inference_devices is None and os.environ.get("CUDA_VISIBLE_DEVICES"):
            args.inference_devices = "auto"

    sources = [p for p in (args.video, args.images_dir, args.raw_dir) if p is not None]
    if len(sources) > 1:
        parser.error("Choose one of --video, --images-dir or --raw-dir.")
    if (args.review_base or args.reuse_preprocess) and not args.work_dir:
        parser.error("Supply --work-dir when reviewing an initial solve or reusing preprocessing.")
    if args.review_bundle and not (args.images_dir or args.review_base):
        parser.error("Use --images-dir or --review-base with --review-bundle.")
    if not sources and not (args.review_base or args.review_bundle or args.reuse_preprocess):
        parser.error("Provide --video clip.mp4 or --images-dir frames --fps 50.")
    if args.video and not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if sources and not args.video and not sources[0].is_dir():
        parser.error(f"Frame directory not found: {sources[0]}")
    if args.frame_start is not None and args.frame_end is not None and args.frame_start > args.frame_end:
        parser.error("--frame-start must not exceed --frame-end.")
    if not (args.review_base or args.review_bundle):
        from soccer_recon.reconstruction.frame_rate import resolve_fps

        if sources and not args.video and args.fps is None:
            parser.error("Supply the original frame rate for images, e.g. --fps 50.")
        try:
            args.fps = resolve_fps(args.fps, video=args.video, work_dir=args.work_dir if not sources else None)
        except ValueError as exc:
            parser.error(str(exc))
    if not args.review_bundle and not args.config.is_file() and not args.provider:
        parser.error(f"Missing {args.config}. Copy configs/vlm_api_config.example.yaml and configure a vision model.")
    if args.work_dir is None:
        parent = Path("outputs")
        parent.mkdir(exist_ok=True)
        source = args.review_bundle or sources[0]
        args.work_dir = Path(tempfile.mkdtemp(prefix=f"{source.stem[:60]}_", dir=parent))
    return args


def _preview(web):
    handler = partial(SimpleHTTPRequestHandler, directory=str(web))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        print(f"Preview: http://127.0.0.1:{server.server_port}/  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv=None):
    # Keep the first examples usable before the project dependencies are installed.
    argv = sys.argv[1:] if argv is None else argv
    if "-h" in argv or "--help" in argv:
        print("usage:", USAGE % {"prog": Path(__file__).name})
        print(DESCRIPTION)
        print("""
  python scripts/api_reconstruct.py --video clip.mp4 --preview
  python scripts/api_reconstruct.py --images-dir frames --fps 50 --preview

Activate the project Python environment (3.10+) and configure configs/vlm_api_config.yaml.
Choose a segment with --frame-start and --frame-end (inclusive).
Results go in a new outputs/ directory. Omit --preview for batch runs.
Use --help-all for advanced options.""")
        return
    if sys.version_info < (3, 10):
        sys.exit("Activate the reconstruction environment with Python 3.10 or newer.")
    _runtime_defaults()
    try:
        from soccer_recon.reconstruction import run_api_reconstruction as api
    except ModuleNotFoundError as exc:
        sys.exit(f"Missing {exc.name} in {sys.executable}. Activate the reconstruction environment.")

    parser = api.build_parser(quickstart=True)
    args = _parse_args(parser, argv)
    if not args.list_models:
        print(f"Output: {args.work_dir}", flush=True)
        if not args.review_bundle and (args.visual_review or args.review_base):
            print("Visual review enabled. Live vision providers receive images and may charge for these requests.", flush=True)
    api.run_pipeline(parser, args, check_config=True)
    if args.list_models:
        return
    web = args.work_dir / "web"
    print(f"Replay: {web}", flush=True)
    if args.preview:
        _preview(web)


if __name__ == "__main__":
    main()
