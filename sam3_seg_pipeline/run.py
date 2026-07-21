"""CLI: a folder of images -> weld/ground/surface-state masks + weld line(s).

Each image file is one item (single candidate frame). For multi-frame
candidates per item (e.g. several keyframes from one recording), use the
Python API: WeldMaskPipeline.run({name: [frame, ...]}).

Example:
  python -m sam3_seg_pipeline.run \\
      --model /path/to/sam3.pt --images 'keyframes/*.png' --out out/ \\
      --crop 517,340,794,527 --group-regex '(sampleA|sampleB)'
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import cv2
import numpy as np

from .pipeline import PipelineConfig, WeldMaskPipeline


def overlay(res) -> np.ndarray:
    vis = cv2.cvtColor(res.gray, cv2.COLOR_GRAY2BGR)
    for mask, color, alpha in (
        (res.ground, (180, 180, 0), 0.45),
        (res.polished, (200, 0, 200), 0.55),
        (res.clean, (0, 0, 255), 0.65),
    ):
        m = mask > 0
        vis[m] = (vis[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="sam3 checkpoint path")
    ap.add_argument("--images", required=True, help="glob of input images")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--crop", default=None, help="fixed crop x0,y0,x1,y1 (else auto)")
    ap.add_argument(
        "--group-regex",
        default=None,
        help="regex with one capture group applied to the file stem; items in "
        "one group share one weld line (default: all in one group)",
    )
    ap.add_argument("--weld-prompt", default=None, help="override the weld prompt")
    args = ap.parse_args()

    files = sorted(glob.glob(args.images))
    if not files:
        raise SystemExit(f"no images match: {args.images}")
    items = {
        Path(f): cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in files
    }
    items = {p.stem: [img] for p, img in items.items() if img is not None}

    kwargs = {}
    if args.crop:
        kwargs["crop_box"] = tuple(int(v) for v in args.crop.split(","))
    if args.weld_prompt:
        kwargs["weld_prompt"] = args.weld_prompt
    pipe = WeldMaskPipeline(PipelineConfig(model_path=args.model, **kwargs))

    if args.group_regex:
        pattern = re.compile(args.group_regex)

        def group_of(name: str) -> str:
            m = pattern.search(name)
            return m.group(1) if m else "ungrouped"
    else:
        def group_of(name: str) -> str:
            return "all"

    result = pipe.run(items, group_of=group_of)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"crop_box": list(result.crop_box), "items": {}, "weld_lines": {}}
    for name, res in result.items.items():
        for suffix, mask in (
            ("weld_mask", res.clean),
            ("weld_polished_mask", res.polished),
            ("ground_mask", res.ground),
            ("surface_state", res.surface_state),
        ):
            cv2.imwrite(str(out / f"{name}_{suffix}.png"), mask * (255 if mask.max() <= 1 else 1))
        cv2.imwrite(str(out / f"{name}_verify.png"), overlay(res))
        report["items"][name] = {
            "group": res.group,
            "clean_px": int(res.clean.sum()),
            "polished_px": int(res.polished.sum()),
            "ground_px": int(res.ground.sum()),
        }
    for group, line in result.weld_lines.items():
        cv2.imwrite(str(out / f"{group}_weld_line.png"), line * 255)
        report["weld_lines"][group] = {"px": int(line.sum())}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"crop_box: {result.crop_box}")
    print(f"{len(result.items)} items, {len(result.weld_lines)} weld line(s) -> {out}")


if __name__ == "__main__":
    main()
