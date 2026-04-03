"""
Watermark detection strategies for JPG images.

Three complementary approaches:
  1. FFT-based  — catches tiled / periodic watermarks (logo repeats)
  2. Transparency proxy — catches semi-transparent stamps by looking for
     regions that are brighter/greyer than local surroundings
  3. Edge-cluster — catches text watermarks by finding high-density
     thin-edge blobs on otherwise smooth backgrounds
"""

import cv2
import numpy as np
from typing import Optional


# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

def detect(
    img_bgr: np.ndarray,
    method: str = "auto",
    sensitivity: float = 0.5,
) -> np.ndarray:
    """
    Return a uint8 binary mask (255 = watermark, 0 = clean) for *img_bgr*.

    Parameters
    ----------
    img_bgr    : BGR image loaded with cv2.imread
    method     : "auto" | "fft" | "transparency" | "edge_cluster"
                 "auto" tries all three and OR-combines results
    sensitivity: 0.0 (conservative) – 1.0 (aggressive).  Controls thresholds.
    """
    if method == "fft":
        return _fft_mask(img_bgr, sensitivity)
    elif method == "transparency":
        return _transparency_mask(img_bgr, sensitivity)
    elif method == "edge_cluster":
        return _edge_cluster_mask(img_bgr, sensitivity)
    else:  # auto
        fft   = _fft_mask(img_bgr, sensitivity)
        trans = _transparency_mask(img_bgr, sensitivity)
        edge  = _edge_cluster_mask(img_bgr, sensitivity)
        combined = cv2.bitwise_or(fft, cv2.bitwise_or(trans, edge))
        return _clean_mask(combined)


def detect_from_path(
    path: str,
    method: str = "auto",
    sensitivity: float = 0.5,
) -> Optional[np.ndarray]:
    img = cv2.imread(path)
    if img is None:
        return None
    return detect(img, method=method, sensitivity=sensitivity)


# ─────────────────────────────────────────────
# Strategy 1 — FFT periodic-pattern detection
# ─────────────────────────────────────────────

def _fft_mask(img_bgr: np.ndarray, sensitivity: float) -> np.ndarray:
    """
    Tiled / periodic watermarks produce sharp spikes in the Fourier spectrum.
    We suppress those frequency spikes and look at where the image deviates
    from the reconstructed 'clean' version.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f    = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag  = np.log1p(np.abs(fshift))

    # Detect outlier frequency peaks above mean + k*std
    k = 3.0 - sensitivity * 1.5          # lower k = more aggressive
    thresh = mag.mean() + k * mag.std()
    spike_mask = (mag > thresh).astype(np.uint8)

    # Zero out spikes, reconstruct and compare
    fshift_clean = fshift.copy()
    fshift_clean[spike_mask == 1] = 0
    reconstructed = np.abs(np.fft.ifft2(np.fft.ifftshift(fshift_clean)))
    reconstructed = np.clip(reconstructed, 0, 255).astype(np.float32)

    diff = np.abs(gray - reconstructed)
    diff_norm = (diff / (diff.max() + 1e-8) * 255).astype(np.uint8)

    t = int(180 - sensitivity * 60)      # threshold 120–180
    _, mask = cv2.threshold(diff_norm, t, 255, cv2.THRESH_BINARY)
    return _clean_mask(mask)


# ─────────────────────────────────────────────
# Strategy 2 — Transparency / semi-transparent stamp
# ─────────────────────────────────────────────

def _transparency_mask(img_bgr: np.ndarray, sensitivity: float) -> np.ndarray:
    """
    Semi-transparent watermarks appear as regions where:
      • local saturation is suppressed (greyish tint)
      • local brightness is higher than surrounding texture
    We build a 'watermark likelihood' score per pixel.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    # Large-kernel blur = what the image 'should' look like without stamp
    ksize = 51
    v_blur = cv2.GaussianBlur(v, (ksize, ksize), 0)
    s_blur = cv2.GaussianBlur(s, (ksize, ksize), 0)

    # Regions brighter than surroundings AND desaturated
    brightness_excess = np.clip(v - v_blur, 0, None)
    saturation_loss   = np.clip(s_blur - s, 0, None)

    score = brightness_excess * 0.5 + saturation_loss * 0.5
    score = (score / (score.max() + 1e-8) * 255).astype(np.uint8)

    t = int(200 - sensitivity * 80)      # 120–200
    _, mask = cv2.threshold(score, t, 255, cv2.THRESH_BINARY)
    return _clean_mask(mask)


# ─────────────────────────────────────────────
# Strategy 3 — Edge-cluster text detection
# ─────────────────────────────────────────────

def _edge_cluster_mask(img_bgr: np.ndarray, sensitivity: float) -> np.ndarray:
    """
    Text watermarks have dense thin edges clustered in localised blobs.
    We use Canny → dilate → find blobs with high edge density.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Adaptive edge strength thresholds
    med   = np.median(gray)
    low   = int(max(0,   (1.0 - sensitivity * 0.4) * 0.66 * med))
    high  = int(min(255, (1.0 - sensitivity * 0.2) * 1.33 * med))
    edges = cv2.Canny(gray, low, high)

    # Dilate to merge nearby strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    dilated = cv2.dilate(edges, kernel, iterations=2)

    # Keep only blobs where edge density > threshold
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dilated)
    edge_density_thresh = 0.08 - sensitivity * 0.04   # 0.04–0.08

    h, w = gray.shape
    result = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, n_labels):
        x, y, bw, bh, area = stats[i][:5]
        # Skip giant blobs (probably the whole image)
        if area > 0.5 * h * w:
            continue
        blob_mask  = (labels == i).astype(np.uint8)
        edge_count = np.sum(edges[blob_mask == 1] > 0)
        density    = edge_count / (area + 1e-8)
        if density > edge_density_thresh:
            result[blob_mask == 1] = 255

    return _clean_mask(result)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _clean_mask(mask: np.ndarray, min_blob_px: int = 50) -> np.ndarray:
    """
    Morphological clean-up:
      • Remove tiny isolated specks (< min_blob_px)
      • Dilate slightly so inpainting covers watermark edges cleanly
    """
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # Remove tiny blobs
    n, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    clean = np.zeros_like(closed)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_blob_px:
            clean[labels == i] = 255

    dilated = cv2.dilate(clean, kernel_dilate, iterations=1)
    return dilated
