"""
Watermark Remover — Gradio Web App

Run:
    python app.py

Workflow:
  1. Upload a JPG photo.
  2. Click "Auto-Detect" to auto-generate a watermark mask, or
     paint over the watermark manually using the brush tool.
  3. Choose a removal method (Telea / Navier-Stokes / LaMa AI).
  4. Click "Remove Watermark".
  5. Download the cleaned image.
"""

import cv2
import numpy as np
import gradio as gr
from PIL import Image

import watermark_detector as wmd
import watermark_remover   as wmr

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def mask_to_pil(mask: np.ndarray) -> Image.Image:
    """Convert a uint8 binary mask to an RGBA overlay (red semi-transparent)."""
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask > 0] = [220, 50, 50, 180]   # red overlay
    return Image.fromarray(rgba, "RGBA")


def composite_overlay(img_pil: Image.Image, mask: np.ndarray) -> Image.Image:
    """Draw the red mask overlay on top of the image for preview."""
    base  = img_pil.convert("RGBA")
    over  = mask_to_pil(mask)
    return Image.alpha_composite(base, over).convert("RGB")


# ─────────────────────────────────────────────
# Core callbacks
# ─────────────────────────────────────────────

def auto_detect(
    image: Image.Image,
    method: str,
    sensitivity: float,
) -> tuple[Image.Image, Image.Image, str]:
    """
    Detect watermark regions and return:
      - preview image (original + red overlay)
      - mask image (greyscale)
      - status message
    """
    if image is None:
        return None, None, "Please upload an image first."

    bgr  = pil_to_bgr(image)
    mask = wmd.detect(bgr, method=method.lower().replace(" ", "_"), sensitivity=sensitivity)

    coverage = 100 * mask.sum() / (255 * mask.size)
    msg = f"Detected ~{coverage:.1f}% of the image as watermark."

    preview = composite_overlay(image, mask)
    mask_pil = Image.fromarray(mask)

    return preview, mask_pil, msg


def remove_watermark(
    image: Image.Image,
    mask_image: Image.Image,
    drawn_mask_data: dict,
    use_drawn: bool,
    removal_method: str,
    inpaint_radius: int,
) -> tuple[Image.Image, str]:
    """
    Remove the watermark from the image.

    If the user painted a manual mask (use_drawn=True) that drawing takes
    priority; otherwise the auto-detected mask is used.
    """
    if image is None:
        return None, "Please upload an image first."

    bgr = pil_to_bgr(image)

    # Resolve which mask to use
    if use_drawn and drawn_mask_data is not None:
        # Gradio ImageEditor returns {"background": ..., "layers": [...], "composite": ...}
        composite = drawn_mask_data.get("composite")
        if composite is not None:
            drawn_np = np.array(composite)
            # Extract alpha channel or use luminance of painted strokes
            if drawn_np.shape[2] == 4:
                mask = (drawn_np[:, :, 3] > 10).astype(np.uint8) * 255
            else:
                gray = cv2.cvtColor(drawn_np, cv2.COLOR_RGB2GRAY)
                _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        else:
            mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
    elif mask_image is not None:
        mask = np.array(mask_image.convert("L"))
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    else:
        return image, "No mask found. Run Auto-Detect or draw a mask first."

    if mask.max() == 0:
        return image, "Mask is empty — nothing to remove."

    method_map = {
        "Telea (fast)":              "telea",
        "Navier-Stokes (quality)":   "ns",
        "LaMa AI (best, slow)":      "lama",
    }
    method_key = method_map.get(removal_method, "telea")

    result_bgr = wmr.remove(bgr, mask, method=method_key, inpaint_radius=inpaint_radius)
    result_pil = bgr_to_pil(result_bgr)

    coverage = 100 * mask.sum() / (255 * mask.size)
    msg = f"Done. Inpainted ~{coverage:.1f}% of the image using '{removal_method}'."
    if method_key == "lama" and not wmr.lama_available():
        msg += " (LaMa not installed — used Telea as fallback.)"

    return result_pil, msg


# ─────────────────────────────────────────────
# UI Layout
# ─────────────────────────────────────────────

_DETECT_METHODS = ["Auto", "FFT", "Transparency", "Edge Cluster"]
_REMOVE_METHODS = ["Telea (fast)", "Navier-Stokes (quality)", "LaMa AI (best, slow)"]

_CSS = """
.gradio-container { font-family: "Inter", sans-serif; }
h1 { text-align: center; }
.status-box { font-size: 0.9em; color: #555; }
"""

with gr.Blocks(title="Smart Watermark Remover") as demo:
    gr.Markdown("# Smart Watermark Remover")
    gr.Markdown(
        "Upload a **JPG photo**, auto-detect the watermark (or paint it manually), "
        "then hit **Remove Watermark** to clean the image."
    )

    with gr.Row():
        # ── Left column: input & controls ──────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 1. Upload Image")
            input_image = gr.Image(
                label="Input JPG",
                type="pil",
                image_mode="RGB",
            )

            gr.Markdown("### 2a. Auto-Detect Watermark")
            with gr.Row():
                detect_method = gr.Dropdown(
                    _DETECT_METHODS,
                    value="Auto",
                    label="Detection method",
                    scale=2,
                )
                sensitivity = gr.Slider(
                    0.1, 0.9, value=0.5, step=0.05,
                    label="Sensitivity",
                    scale=3,
                )
            detect_btn = gr.Button("Auto-Detect", variant="secondary")

            gr.Markdown("### 2b. Manual Mask (optional)")
            manual_mask = gr.ImageEditor(
                label="Paint over the watermark (brush tool)",
                type="pil",
                brush=gr.Brush(colors=["#FF0000"], color_mode="fixed"),
                layers=False,
                height=300,
            )
            use_drawn = gr.Checkbox(
                label="Use my manual mask instead of auto-detect",
                value=False,
            )

        # ── Right column: previews & output ────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### Auto-Detect Preview")
            preview_image = gr.Image(
                label="Detected regions (red overlay)",
                type="pil",
                interactive=False,
            )
            # Hidden mask passed between detect and remove
            mask_state = gr.Image(
                label="Mask (internal)",
                type="pil",
                visible=False,
            )

            gr.Markdown("### 3. Remove Watermark")
            with gr.Row():
                remove_method = gr.Dropdown(
                    _REMOVE_METHODS,
                    value="Telea (fast)",
                    label="Removal engine",
                    scale=3,
                )
                inpaint_r = gr.Slider(
                    1, 15, value=3, step=1,
                    label="Inpaint radius (OpenCV only)",
                    scale=2,
                )
            remove_btn  = gr.Button("Remove Watermark", variant="primary")
            status_text = gr.Textbox(
                label="Status",
                interactive=False,
                elem_classes=["status-box"],
            )

            gr.Markdown("### Result")
            output_image = gr.Image(
                label="Cleaned image",
                type="pil",
                interactive=False,
            )

    # ── Wire detect button ──────────────────────────────────────────
    detect_btn.click(
        fn=auto_detect,
        inputs=[input_image, detect_method, sensitivity],
        outputs=[preview_image, mask_state, status_text],
    )

    # ── Wire remove button ──────────────────────────────────────────
    remove_btn.click(
        fn=remove_watermark,
        inputs=[
            input_image,
            mask_state,
            manual_mask,
            use_drawn,
            remove_method,
            inpaint_r,
        ],
        outputs=[output_image, status_text],
    )

    # ── Auto-populate manual mask canvas when image is uploaded ─────
    input_image.change(
        fn=lambda img: img,
        inputs=[input_image],
        outputs=[manual_mask],
    )

    gr.Markdown(
        "---\n"
        "**Tips:** For faint semi-transparent logos try *Transparency* detection. "
        "For text stamps try *Edge Cluster*. "
        "For watermark tiles that repeat across the whole image try *FFT*. "
        "*LaMa AI* gives the best fill quality but requires "
        "`pip install simple-lama-inpainting` and ~1 GB of model weights."
    )


if __name__ == "__main__":
    demo.launch(share=False, inbrowser=True, theme=gr.themes.Soft())
