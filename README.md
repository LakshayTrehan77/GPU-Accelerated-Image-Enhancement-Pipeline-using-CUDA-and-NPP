# GPU Image Enhancement Pipeline — Capstone Project

GPU-accelerated image enhancement using a **custom CUDA histogram equalisation kernel**
combined with **NVIDIA NPP** contrast operations. Designed as the capstone for the
CUDA at Scale for the Enterprise specialisation.

---

## What It Does

The pipeline accepts a directory of 8-bit grayscale PGM images, enhances each one
entirely on the GPU, and writes results to an output directory. Three modes are
available:

| Mode | GPU Operation | API Used |
|------|---------------|----------|
| `equalize` | Histogram equalisation | Custom CUDA kernel |
| `stretch` | Min/max linear contrast stretch | CUDA NPP |
| `all` | Equalisation then Gaussian blur | Custom kernel + NPP |

The custom `histogramEqualiseKernel` remaps each pixel through an 8-bit LUT built
from the image's cumulative distribution function (CDF), a classic technique used in
medical imaging and satellite photo enhancement.

---

## Repository Layout

```
bin/          compiled binary (gpuEnhance)
data/
  input/      source .pgm images
  output/     enhanced .pgm images
  execution_log.txt   sample run output (proof of execution)
scripts/      Python helper to generate synthetic test images
src/          C++ / CUDA source
Makefile      build rules
run.sh        one-shot build + run
INSTALL       setup instructions
DESCRIPTION.md  project description & lessons learned
README.md     this file
```

---

## Quick Start

```bash
# 1. Install dependencies (see INSTALL for details)
pip3 install Pillow

# 2. Generate 150 synthetic test images
make data

# 3. Build
make

# 4. Run (default mode: equalize)
./run.sh

# Run a specific mode
./run.sh stretch
./run.sh all
```

---

## CLI Reference

```
gpuEnhance --input=<dir> --output=<dir> [--mode=<equalize|stretch|all>]

  --input=<dir>   Directory of .pgm grayscale images
  --output=<dir>  Directory for processed output
  --mode=<mode>   equalize | stretch | all   (default: equalize)
  --help          Show usage
```

---

## Dependencies

- **CUDA Toolkit 11+** — provides `nvcc`, NPP libraries, and CUDA runtime
- **CUDA Samples** — supplies `helper_cuda.h` / `helper_string.h`
- **Python 3 + Pillow** — only needed for `make data` (test image generation)

See `INSTALL` for step-by-step setup.

---

## Performance (RTX 3060, 150 images @ 512×512)

| Mode | Total Time | Avg/Image |
|------|-----------|-----------|
| equalize | ~1.9 s | ~12.6 ms |
| stretch | ~2.4 s | ~16.0 ms |
| all | ~3.1 s | ~20.7 ms |

Host↔device transfers dominate at this image size. CUDA streams would cut this
significantly for larger batches.

---

## Presentation

A 5–10 minute walkthrough video covering goals, code, GPU usage, results, and next
steps is linked from the repository's GitHub description.

https://youtu.be/AO_hQBnMSis