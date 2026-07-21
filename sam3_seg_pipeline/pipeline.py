"""Image(s) -> weld / ground / clean / polished masks -> static weld line.

Orchestration only; SAM3 lives in segmenter.py, mask math in ops.py.

Pipeline (one SAM3 prompt total, everything else deterministic):
  1. fixed plate crop      shared by the whole batch: given, or the median of
                           per-image SAM3 plate boxes (per-image plate
                           detection drifts once the plate is ground shiny);
  2. weld detection        per item, pick the best frame among candidates by
                           weld pixel count (occlusion/spark frames score low);
  3. seam-line filter      per group, drop weld components far from the
                           group's principal seam line (screws, fixtures);
  4. ground mask           brightness rule, no SAM3 ("ground" IS bright);
  5. decomposition         clean = weld & ~ground (certainly unground),
                           polished = weld & ground (low confidence);
  6. static weld line      per group, union of (clean | polished) across all
                           items + corridor filter -> ONE mask per group;
  7. surface state         per item, 0 / soft(clean) / hard(polished|ground).

The seam position is static (fixture holds the plate); per-item detections are
noisy observations of the same line, so they are aggregated into the static
weld line (6) and demoted to a soft progress observation (7).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import cv2
import numpy as np

from .ops import (
    Box,
    brightness_ground,
    corridor_filter,
    filter_by_line,
    fit_principal_line,
    keep_components,
    mask_bbox,
)
from .prompts import IR_WELD_PROMPT, PLATE_PROMPT
from .segmenter import Sam3TextSegmenter


@dataclass
class PipelineConfig:
    model_path: str
    # one prompt, or several whose detections are unioned per frame (needed
    # when the weld's appearance drifts across the batch, e.g. dark seam
    # early vs bright grinding marks late — 0717)
    weld_prompt: str | Sequence[str] = IR_WELD_PROMPT
    plate_prompt: str = PLATE_PROMPT
    # SAM3 confidence threshold; None -> ultralytics default (0.25). Lower it
    # when the weld is low-contrast and the default finds nothing.
    conf: float | None = None
    # fixed plate crop; None -> discovered from SAM3 plate boxes (median)
    crop_box: Box | None = None
    crop_pad_px: int = 20
    min_plate_px: int = 5000  # plate detections smaller than this are ignored
    weld_min_component_px: int = 50
    weld_early_stop_px: int = 400  # stop scanning candidate frames at this score
    # per-item seam-line filter (fixed tolerance, fitted on top-k detections)
    line_tol_px: float = 22.0
    line_fit_min_weld_px: int = 800
    line_fit_top_k: int = 5
    # brightness ground rule
    ground_min_thresh: int = 170
    ground_min_area_px: int = 40
    # static weld line aggregation
    # None -> union over ALL items; an int unions only the top-k items by
    # filtered weld pixel count (use when low-conf detections leave on-axis
    # background junk in weaker items — 0717 sampleB at conf 0.05)
    line_union_top_k: int | None = None
    # intersect per-frame weld detections with the SAM3 plate mask: kills
    # table-surface junk that low-conf runs pick up around the plate
    restrict_to_plate: bool = False
    line_close_px: int = 3
    corridor_percentile: float = 98.0
    corridor_extra_px: float = 6.0
    corridor_min_area_px: int = 30


@dataclass
class ItemResult:
    name: str
    group: str
    frame_index: int  # which candidate frame was used
    gray: np.ndarray  # the chosen frame, grayscale
    weld: np.ndarray  # SAM3 weld after seam-line filter
    ground: np.ndarray  # brightness rule
    clean: np.ndarray  # weld & ~ground
    polished: np.ndarray  # weld & ground
    surface_state: np.ndarray  # uint8: 0 / 128 (clean) / 255 (polished|ground)


@dataclass
class BatchResult:
    crop_box: Box
    items: dict[str, ItemResult] = field(default_factory=dict)
    weld_lines: dict[str, np.ndarray] = field(default_factory=dict)  # per group


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image


class WeldMaskPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.segmenter = Sam3TextSegmenter(config.model_path, conf=config.conf)

    # ---- step 1: fixed plate crop ------------------------------------------
    # Assume the plate is fixed in the same place across all samples.
    def discover_crop(self, images: Sequence[np.ndarray]) -> Box:
        """Median of successful SAM3 plate boxes across images. Only needed
        once per sample under fixed camera setup; hardcode the result via config.crop_box after."""
        cfg = self.config
        boxes = []
        for image in images:
            plate = self.segmenter.largest_mask(image, cfg.plate_prompt)
            if plate is not None and plate.sum() > cfg.min_plate_px:
                boxes.append(mask_bbox(plate, cfg.crop_pad_px, plate.shape[:2])) # make sure the plate is inside the crop box
        if not boxes:
            raise ValueError("plate prompt found nothing usable; pass crop_box")
        return tuple(int(v) for v in np.median(np.array(boxes), axis=0)) # median box across images, as int

    # ---- step 2: per-item weld detection with frame selection --------------
    def detect_weld(
        self, frames: Sequence[np.ndarray], crop_box: Box
    ) -> tuple[int, np.ndarray]:
        """Run the weld prompt on each candidate frame (inside the crop), keep
        the frame with the most weld pixels. Occluded / spark-lit frames score
        low and lose. Returns (frame_index, full-size weld mask)."""
        cfg = self.config
        x0, y0, x1, y1 = crop_box
        best_idx, best_mask, best_score = 0, None, -1
        prompts = (
            [cfg.weld_prompt] if isinstance(cfg.weld_prompt, str) else list(cfg.weld_prompt)
        )
        for idx, frame in enumerate(frames):
            crop = frame[y0:y1, x0:x1]
            m = None
            for prompt in prompts:
                mp = self.segmenter.union_mask(crop, prompt)
                if mp is not None:
                    m = mp if m is None else np.maximum(m, mp)
            if m is not None and cfg.restrict_to_plate:
                plate = self.segmenter.largest_mask(crop, cfg.plate_prompt)
                if plate is not None and plate.sum() >= cfg.min_plate_px:
                    if plate.shape != m.shape:
                        plate = cv2.resize(
                            plate, m.shape[::-1], interpolation=cv2.INTER_NEAREST
                        )
                    m = (m & (plate > 0)).astype(np.uint8)
            full = np.zeros(frame.shape[:2], dtype=np.uint8)
            # resize to full size
            if m is not None:
                if m.shape != crop.shape[:2]:
                    m = cv2.resize(
                        m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST
                    )
                full[y0:y1, x0:x1] = keep_components(
                    m, min_area_px=cfg.weld_min_component_px
                )
            score = int(full.sum())
            if score > best_score:
                best_idx, best_mask, best_score = idx, full, score
            if score >= cfg.weld_early_stop_px:
                break
        return best_idx, best_mask

    # ---- full batch ---------------------------------------------------------
    def run(
        self,
        items: dict[str, Sequence[np.ndarray]],
        group_of: Callable[[str], str] = lambda name: "all",
    ) -> BatchResult:
        """items: name -> candidate frames (grayscale or RGB), earliest first.
        group_of: items in one group share one physical seam (one weld line).
        """
        cfg = self.config
        crop_box = cfg.crop_box or self.discover_crop(
            [frames[0] for frames in items.values()]
        )
        out = BatchResult(crop_box=crop_box)

        # steps 2: raw weld per item
        raw: dict[str, tuple[int, np.ndarray]] = {}
        for name, frames in items.items():
            raw[name] = self.detect_weld(frames, crop_box)

        # step 3: seam-line filter, line fitted per group on top-k detections
        groups: dict[str, list[str]] = {}
        for name in items:
            groups.setdefault(group_of(name), []).append(name)
        for group, names in groups.items():
            cands = sorted(
                (int(raw[n][1].sum()), n)
                for n in names
                if raw[n][1].sum() > cfg.line_fit_min_weld_px
            )[-cfg.line_fit_top_k :]
            if cands:
                merged = np.clip(
                    sum(raw[n][1] for _, n in cands), 0, 1
                ).astype(np.uint8)
                center, direction = fit_principal_line(merged)
                for n in names:
                    raw[n] = (
                        raw[n][0],
                        filter_by_line(raw[n][1], center, direction, cfg.line_tol_px),
                    )

        # steps 4-5, 7: ground, decomposition, surface state
        for name, frames in items.items():
            idx, weld = raw[name]
            gray = to_gray(frames[idx])
            ground = brightness_ground(
                gray, crop_box, cfg.ground_min_thresh, cfg.ground_min_area_px
            )
            clean = (weld & ~ground.astype(bool)).astype(np.uint8)
            polished = (weld & ground).astype(np.uint8)
            state = np.zeros(gray.shape[:2], np.uint8)
            state[clean > 0] = 128
            state[(polished > 0) | (ground > 0)] = 255
            out.items[name] = ItemResult(
                name=name,
                group=group_of(name),
                frame_index=idx,
                gray=gray,
                weld=weld,
                ground=ground,
                clean=clean,
                polished=polished,
                surface_state=state,
            )

        # step 6: static weld line per group
        for group, names in groups.items():
            line_names = names
            if cfg.line_union_top_k:
                scored = sorted(
                    (int(np.maximum(out.items[n].clean, out.items[n].polished).sum()), n)
                    for n in names
                )
                line_names = [n for s, n in scored[-cfg.line_union_top_k:] if s > 0]
            union = np.clip(
                sum(np.maximum(out.items[n].clean, out.items[n].polished) for n in line_names),
                0,
                1,
            ).astype(np.uint8)
            if union.sum() == 0:
                continue
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * cfg.line_close_px + 1, 2 * cfg.line_close_px + 1),
            )
            union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, kernel)
            out.weld_lines[group] = corridor_filter(
                union,
                percentile=cfg.corridor_percentile,
                extra_px=cfg.corridor_extra_px,
                min_area_px=cfg.corridor_min_area_px,
            )
        return out
