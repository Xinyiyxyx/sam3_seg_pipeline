"""Pure numpy/cv2 mask operations. No SAM3, no I/O."""
from __future__ import annotations

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # (x0, y0, x1, y1)


def mask_bbox(mask: np.ndarray, pad: int, shape: tuple[int, int]) -> Box:
    """Padded bounding box of a binary mask, clipped to image shape."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("empty mask has no bounding box")
    h, w = shape
    return (
        max(int(xs.min()) - pad, 0),
        max(int(ys.min()) - pad, 0),
        min(int(xs.max()) + 1 + pad, w),
        min(int(ys.max()) + 1 + pad, h),
    )


def keep_components(
    mask: np.ndarray, min_area_px: int = 50, close_px: int = 2
) -> np.ndarray:
    """Morphological close, then drop tiny components but keep ALL large ones
    (a partially ground seam is legitimately fragmented)."""
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    if close_px > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area_px:
            keep[labels == i] = 1
    return keep


def brightness_ground(
    gray: np.ndarray,
    crop_box: Box,
    min_thresh: int = 170,
    min_area_px: int = 40,
) -> np.ndarray:
    """Ground/polished mask from brightness alone: "ground" IS the bright
    region, so a threshold beats a segmentation model here. Threshold is
    max(Otsu-on-crop, min_thresh) to survive both dark and mostly-bright crops.
    """
    x0, y0, x1, y1 = crop_box
    crop = gray[y0:y1, x0:x1]
    otsu, _ = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(float(otsu), float(min_thresh))
    mask = np.zeros(gray.shape[:2], np.uint8)
    mask[y0:y1, x0:x1] = (crop >= thresh).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return keep_components(mask, min_area_px=min_area_px, close_px=0)


def fit_principal_line(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(center, unit direction) of the principal axis of mask pixels (SVD)."""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    center = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    return center, vt[0]


def _perp_dist(pts: np.ndarray, center: np.ndarray, direction: np.ndarray) -> np.ndarray:
    d = pts - center
    return np.abs(d[..., 0] * direction[1] - d[..., 1] * direction[0])


def filter_by_line(
    mask: np.ndarray,
    center: np.ndarray,
    direction: np.ndarray,
    tol_px: float,
) -> np.ndarray:
    """Drop connected components whose centroid strays more than tol_px from
    the line (kills detections that jumped onto screws/fixtures)."""
    num, labels, _, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, num):
        if _perp_dist(cents[i], center, direction) <= tol_px:
            keep[labels == i] = 1
    return keep


def corridor_filter(
    mask: np.ndarray,
    percentile: float = 98.0,
    extra_px: float = 6.0,
    min_area_px: int = 30,
) -> np.ndarray:
    """Line filter with an adaptive corridor width: fit the principal axis on
    the mask itself, keep components whose centroid lies within
    (percentile-th distance + extra_px). Used on the cross-image UNION, which
    is thicker than any single detection, hence adaptive rather than fixed."""
    center, direction = fit_principal_line(mask)
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    corridor = np.percentile(_perp_dist(pts, center, direction), percentile) + extra_px
    num, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros_like(mask)
    for i in range(1, num):
        near = _perp_dist(cents[i], center, direction) <= corridor
        if near and stats[i, cv2.CC_STAT_AREA] >= min_area_px:
            keep[labels == i] = 1
    return keep
