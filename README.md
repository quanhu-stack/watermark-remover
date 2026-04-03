# Smart Watermark Remover

A Python web app that **intelligently detects and removes watermarks** from JPG photos.

---

## Features

| | |
|---|---|
| **Three detection strategies** | FFT (periodic logos), Transparency (semi-transparent stamps), Edge-cluster (text marks) |
| **Auto-mode** | Runs all three detectors and combines results |
| **Manual brush masking** | Paint directly over the watermark if auto-detect misses it |
| **Three removal engines** | Telea (fast), Navier-Stokes (quality), LaMa AI (best) |
| **Interactive UI** | Gradio web app with before/after preview |

---

## Quick Start

```bash
# 1. Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the app
python app.py
```

Open http://localhost:7860 in your browser.

---

## Optional: LaMa AI Inpainting (best quality)

LaMa fills large or complex masked areas much better than OpenCV. It requires ~1 GB of
model weights (auto-downloaded on first run).

```bash
pip install simple-lama-inpainting
```

Then select **"LaMa AI (best, slow)"** in the Removal Engine dropdown.

---

## How It Works

### Detection (`watermark_detector.py`)

| Method | Best for |
|---|---|
| **FFT** | Watermarks that repeat in a tile pattern across the image |
| **Transparency** | Semi-transparent logos/stamps (brighter, less saturated than surroundings) |
| **Edge Cluster** | Text watermarks (dense thin-edge blobs on smooth backgrounds) |
| **Auto** | Combines all three with `OR` logic |

### Removal (`watermark_remover.py`)

| Engine | Speed | Quality | Notes |
|---|---|---|---|
| **Telea** | Fast | Good | Best for small/thin marks |
| **Navier-Stokes** | Medium | Better | Smoother fills |
| **LaMa AI** | Slow | Best | Handles large regions; needs `simple-lama-inpainting` |

---

## Project Structure

```
WaterMark_Remove/
├── app.py                  # Gradio web UI
├── watermark_detector.py   # Detection algorithms
├── watermark_remover.py    # Inpainting engines
├── requirements.txt
└── README.md
```

---

## Limitations & Roadmap

- Currently supports **JPG/PNG** input (JPEG output).
- Very dark or complex textured watermarks may need manual masking.
- Planned: batch processing, PDF support, CLI interface.
