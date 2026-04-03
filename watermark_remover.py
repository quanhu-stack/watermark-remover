"""
Watermark removal engines.

Provides two strategies:
  • OpenCV inpainting  (Telea / Navier-Stokes) — fast, no GPU required
  • LaMa inpainting   (AI, simple-lama-inpainting) — higher quality for
                       large or complex regions, falls back to OpenCV if
                       the library is not installed

Both functions accept a BGR image + binary mask and return a BGR image.
"""

import cv2
import numpy as np
import importlib
from typing import Literal

# ─────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────

RemoveMethod = Literal["telea", "ns", "lama"]


def remove(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    method: RemoveMethod = "telea",
    inpaint_radius: int = 3,
) -> np.ndarray:
    """
    Remove the watermark region defined by *mask* from *img_bgr*.

    Parameters
    ----------
    img_bgr        : BGR uint8 image
    mask           : uint8 binary mask (255 = region to fill)
    method         : "telea" | "ns" | "lama"
    inpaint_radius : neighbourhood radius for OpenCV methods (default 3)

    Returns
    -------
    Inpainted BGR image as uint8 ndarray.
    """
    if mask is None or mask.max() == 0:
        return img_bgr.copy()

    mask_u8 = _ensure_binary(mask)

    if method == "lama":
        return _lama_remove(img_bgr, mask_u8)
    elif method == "ns":
        return _opencv_remove(img_bgr, mask_u8, cv2.INPAINT_NS, inpaint_radius)
    else:  # telea (default)
        return _opencv_remove(img_bgr, mask_u8, cv2.INPAINT_TELEA, inpaint_radius)


def remove_from_path(
    src_path: str,
    dst_path: str,
    mask: np.ndarray,
    method: RemoveMethod = "telea",
) -> bool:
    """Convenience wrapper that reads from / writes to file paths."""
    img = cv2.imread(src_path)
    if img is None:
        return False
    result = remove(img, mask, method=method)
    return cv2.imwrite(dst_path, result)


# ─────────────────────────────────────────────
# OpenCV inpainting
# ─────────────────────────────────────────────

def _opencv_remove(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    flag: int,
    radius: int,
) -> np.ndarray:
    """
    Thin wrapper around cv2.inpaint.

    For large masked areas (> 5 % of pixels) we do a two-pass inpaint:
    pass 1 with a larger radius to fill the bulk, pass 2 with the
    original radius for detail refinement — this avoids blurry centres.
    """
    coverage = mask.sum() / (255 * mask.size)

    if coverage > 0.05:
        # Pass 1 — coarse fill with larger radius
        coarse = cv2.inpaint(img_bgr, mask, max(radius, 8), flag)
        # Pass 2 — refine seams with original radius
        return cv2.inpaint(coarse, mask, radius, flag)
    else:
        return cv2.inpaint(img_bgr, mask, radius, flag)


# ─────────────────────────────────────────────
# LaMa inpainting
# ─────────────────────────────────────────────

def _lama_remove(img_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Use simple-lama-inpainting (pip install simple-lama-inpainting) when
    available, otherwise fall back to Telea.
    """
    try:
        SimpleLama = importlib.import_module("simple_lama_inpainting").SimpleLama
    except ModuleNotFoundError:
        print(
            "[watermark_remover] simple-lama-inpainting not installed; "
            "falling back to Telea.  Run: pip install simple-lama-inpainting"
        )
        return _opencv_remove(img_bgr, mask, cv2.INPAINT_TELEA, 3)

    # LaMa expects PIL RGB images + PIL L mask
    from PIL import Image

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img  = Image.fromarray(img_rgb)
    pil_mask = Image.fromarray(mask)

    lama = SimpleLama()
    result_pil = lama(pil_img, pil_mask)

    result_bgr = cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)
    return result_bgr


# ─────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────

def _ensure_binary(mask: np.ndarray) -> np.ndarray:
    """Convert any mask representation to uint8 with values 0 / 255."""
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    if mask.max() == 1:
        mask = mask * 255
    return mask


def lama_available() -> bool:
    """Return True if simple-lama-inpainting is importable."""
    try:
        importlib.import_module("simple_lama_inpainting")
        return True
    except ModuleNotFoundError:
        return False
