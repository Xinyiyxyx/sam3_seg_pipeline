# Usage

SAM3 text-prompt segmenter + a weld/grinding pipeline on top. Assumes a SAM3
checkpoint (`.pt`), ultralytics with SAM3 support, and `pip install -e .`.

## 1. Run the current pipeline

An **item** = one observation (e.g. one grinding pass) with one or more
candidate frames. The pipeline runs the weld prompt on every candidate frame
and keeps the frame with the most weld pixels — occluded / spark-lit frames
score low and lose automatically.

```python
from sam3_seg_pipeline import WeldMaskPipeline, PipelineConfig

pipe = WeldMaskPipeline(PipelineConfig(
    model_path="/path/to/sam3.pt",
    crop_box=(517, 340, 794, 527),   # fixed plate crop; None -> auto-discover from plate prompt
    conf=0.05,                       # low-contrast batches (e.g. 0717 sampleB); None -> 0.25 default
))

items = {
    "pass0": [frame0, frame1],       # name -> candidate frames (np.ndarray, gray or RGB),
    "pass1": [frame2],               # earliest first
}
result = pipe.run(items, group_of=lambda name: "all")
```

`group_of` maps item name -> group name. Items in one group share one physical
weld seam and are aggregated into one static weld line per group.

Results:

```python
res = result.items["pass0"]     # per item, all masks 0/1 uint8 full-size:
res.weld                        #   SAM3 weld after seam-line filter
res.ground                      #   bright/ground region (brightness rule, no SAM3)
res.clean                       #   weld & ~ground  (certainly unground)
res.polished                    #   weld & ground   (low confidence)
res.surface_state               #   0 / 128 (clean) / 255 (polished|ground)
res.frame_index                 #   which candidate frame won

result.weld_lines["all"]        # per group: the aggregated static weld line
result.crop_box                 # the crop actually used
```

## 2. Adapt to another task

Only [segmenter.py](sam3_seg_pipeline/segmenter.py) touches SAM3 — for a new
task, start from `Sam3TextSegmenter`:

```python
from sam3_seg_pipeline import Sam3TextSegmenter

seg = Sam3TextSegmenter("/path/to/sam3.pt", conf=0.1)
mask = seg.largest_mask(img, "the metal plate")      # one solid blob → largest candidate
mask = seg.union_mask(img, "the bright seam line")   # fragmented target → union of candidates
# 0/1 uint8, or None if nothing found
```

Post-process with [ops.py](sam3_seg_pipeline/ops.py) (pure numpy/cv2, no SAM3):
`keep_components` (de-noise), `mask_bbox` (mask → crop box),
`brightness_ground` (plain threshold when the target is just "the bright
region"), `fit_principal_line` / `filter_by_line` / `corridor_filter` (drop
components far from a fitted line).

### Prompting notes

- **Describe appearance, not semantics.** "weld protrusion" finds nothing on IR
  frames; "the bright weld seam line" works. See
  [prompts.py](sam3_seg_pipeline/prompts.py).
- **Lower `conf` for low-contrast targets.** Default 0.25 can return nothing;
  we've gone down to 0.05 and cleaned up the extra false positives with ops.
- **Crop before segmenting.** Fewer false positives, faster.
- **Check mask shapes.** SAM3 output size isn't guaranteed to match the input —
  `cv2.resize(..., INTER_NEAREST)` before combining masks.
- **Appearance drift across a batch** → pass multiple prompts as
  `weld_prompt=[...]`; per-frame detections are unioned.
