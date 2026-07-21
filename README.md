# sam3-seg-pipeline

A small, self-contained pipeline built on **SAM3 text-prompt segmentation**:
a folder of images → weld / ground / surface-state masks + one static weld
line per group. One SAM3 prompt does the segmentation; everything else is
deterministic numpy/cv2.

Originally built for grinding data, but the segmentation core
(`segmenter.py`) and mask ops (`ops.py`) are task-agnostic and reusable for
other text-prompt segmentation jobs.

## Install

```bash
pip install -e .
# or straight from GitHub:
# pip install git+https://github.com/Xinyiyxyx/sam3_seg_pipeline.git
```

Needs a SAM3 checkpoint (`.pt`) and an `ultralytics` build with SAM3 support.

## CLI

```bash
sam3-seg \
    --model /path/to/sam3.pt \
    --images 'keyframes/*.png' \
    --out out/ \
    --crop 517,340,794,527 \
    --group-regex '(sampleA|sampleB)'
```

Writes per-item masks (`*_weld_mask.png`, `*_ground_mask.png`,
`*_surface_state.png`, `*_verify.png`), one `<group>_weld_line.png` per group,
and a `report.json`.

## Python API

The reusable core is just the segmenter — two extraction strategies matched to
target shape:

```python
from sam3_seg_pipeline import Sam3TextSegmenter

seg = Sam3TextSegmenter("/path/to/sam3.pt", conf=0.05)
plate = seg.largest_mask(image, "the metal workpiece plate")   # one big blob
weld  = seg.union_mask(image, "the bright weld seam line")      # fragmented target
```

Full multi-frame / multi-group orchestration:

```python
from sam3_seg_pipeline import WeldMaskPipeline, PipelineConfig

pipe = WeldMaskPipeline(PipelineConfig(model_path="/path/to/sam3.pt"))
result = pipe.run({name: [frame, ...]}, group_of=lambda n: "all")
```

## Lessons for prompting

- **Prompt by visual appearance, not semantic category.** "weld protrusion"
  (semantics) finds nothing on IR frames; "the bright weld seam line"
  (appearance) works.
- **Low-contrast targets need a low `conf`.** The 0.25 default may return
  nothing; this pipeline has gone as low as 0.05 (more false positives, cleaned
  up downstream).
- **Crop first.** Restricting SAM3 to a region around the target cuts false
  positives and speeds things up.
- **Don't trust the model's output size.** SAM3 masks aren't guaranteed to
  match the input; check `.shape` and `cv2.resize(..., INTER_NEAREST)` before
  combining masks.

## Layout

| file | role |
|------|------|
| `segmenter.py` | the only SAM3 wrapper (`largest_mask` / `union_mask`) |
| `prompts.py`   | text prompts, with the appearance-vs-semantics note |
| `ops.py`       | pure numpy/cv2 mask ops (component filter, brightness, line fit) |
| `pipeline.py`  | full 7-step orchestration (task-specific) |
| `run.py`       | CLI entry point |

## License

See [LICENSE](LICENSE).
