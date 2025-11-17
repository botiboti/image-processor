# Image Processor

Batch image processing application with real-time preview. Adjust HSV values and sharpness/blur with instant feedback, then apply effects to multiple images simultaneously.

## Installation

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync
```

## Usage

```bash
uv run python main.py
```

1. **Source Folder** - Select folder with images (JPG, PNG, BMP, TIFF, WebP)
2. **Adjust Effects** - Use sliders to modify Hue, Saturation, Value, and Sharpness
3. **Preview/Original** - Toggle button to compare before/after
4. **Output Folder** - Choose where to save processed images
5. **Apply** - Process all images with current settings

## Features

- Real-time preview using shared memory for zero-copy IPC
- Multiprocessing for fast batch operations
- Debounced slider updates for responsive UI
- HSV adjustments and blur/sharpen effects

## Challenges & Solutions

* **Slider responsiveness** → Implemented debounce mechanism
* **Preview rendering** → Separate subprocess with shared memory for zero-copy IPC
* **Actual effects** → Finding right kernel sizes and unsharp mask technique
* **Memory leaks** → Proper cleanup of shared memory and subprocess termination
