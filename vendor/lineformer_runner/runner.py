#!/usr/bin/env python
"""LineFormer subprocess runner — executed with the ISOLATED interpreter only.

LineFormer pins Python 3.8 / PyTorch 1.13 / mmcv-full, so this script never
runs inside the graph-digitizer environment. It is invoked as:

    .venv-lineformer/bin/python vendor/lineformer_runner/runner.py \
        --image panel.png --config <cfg.py> --weights <ckpt.pth> [--device cpu]

and prints exactly one JSON object to stdout:

    {"series": [{"label": null, "score": 1.0, "points": [[x, y], ...]}, ...]}

All diagnostics go to stderr; stdout carries nothing but the JSON contract
that graph_digitizer.extractors.lineformer parses.
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--kp-interval", type=int, default=10,
                        help="mask keypoint sampling interval in px")
    args = parser.parse_args()

    # Make the vendored LineFormer repo importable (infer.py, line_utils.py...).
    lineformer_dir = Path(__file__).resolve().parent.parent / "lineformer"
    sys.path.insert(0, str(lineformer_dir))

    try:
        import mmcv  # noqa: F401
        import infer
    except ImportError as exc:
        print(f"lineformer environment incomplete: {exc}", file=sys.stderr)
        return 3

    import cv2

    img = cv2.imread(args.image)
    if img is None:
        print(f"cannot read image: {args.image}", file=sys.stderr)
        return 2

    print(f"loading model {args.weights} on {args.device}", file=sys.stderr)
    infer.load_model(args.config, args.weights, args.device)
    line_dataseries = infer.get_dataseries(
        img, to_clean=False, mask_kp_sample_interval=args.kp_interval
    )

    series = [
        {
            "label": None,
            "score": 1.0,  # LineFormer's public API exposes no per-line score
            "points": [[float(pt["x"]), float(pt["y"])] for pt in line],
        }
        for line in line_dataseries
        if line
    ]
    json.dump({"series": series}, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
