"""Thin wrapper around ultralytics SAM3 text-prompt segmentation.

The only file that touches SAM3. Everything else is plain numpy/cv2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Accept grayscale (H, W) or color (H, W, 3); return (H, W, 3)."""
    if image.ndim == 2:
        return np.stack([image] * 3, axis=-1)
    return image


class Sam3TextSegmenter:
    """Text prompt -> binary mask(s) on one image."""

    def __init__(self, model_path: str, conf: float | None = None) -> None:
        try:
            from ultralytics.models.sam import SAM3SemanticPredictor
        except ImportError as exc:
            raise ImportError(
                "needs ultralytics with SAM3 support (pip install ultralytics) "
                "plus a sam3 checkpoint"
            ) from exc
        if not Path(model_path).exists():
            raise FileNotFoundError(f"sam3 checkpoint not found: {model_path}")
        overrides = {"model": model_path, "verbose": False}
        if conf is not None:
            # low-contrast targets (e.g. unpainted weld bead in IR) can sit
            # below the default 0.25 confidence; 0.717 batch sampleB needs 0.05
            overrides["conf"] = conf
        self._predictor = SAM3SemanticPredictor(overrides=overrides)

    def largest_mask(self, image: np.ndarray, prompt: str) -> np.ndarray | None:
        """Largest candidate mask, or None. Use for blob-like targets (plate)."""
        rgb = to_rgb(image)
        for result in self._predictor(source=rgb[:, :, ::-1], text=[prompt]):
            if result.masks is None or len(result.masks.data) == 0:
                continue
            masks = result.masks.data.cpu().numpy()
            areas = masks.reshape(len(masks), -1).sum(axis=1)
            return masks[int(np.argmax(areas))].astype(np.uint8)  # return the largest mask among all candidates
        return None

    def union_mask(self, image: np.ndarray, prompt: str) -> np.ndarray | None:
        """Union of ALL candidate masks, or None. Use for targets that may be
        legitimately fragmented (a partially ground weld seam)."""
        rgb = to_rgb(image)
        merged = None
        for result in self._predictor(source=rgb[:, :, ::-1], text=[prompt]):
            if result.masks is None or len(result.masks.data) == 0:
                continue
            masks = result.masks.data.cpu().numpy().astype(np.uint8)
            combined = masks.max(axis=0)
            merged = combined if merged is None else np.maximum(merged, combined)
        return merged
