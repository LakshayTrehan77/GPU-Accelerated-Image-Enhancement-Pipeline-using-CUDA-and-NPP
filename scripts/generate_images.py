#!/usr/bin/env python3
"""Generate synthetic low-contrast grayscale PGM images for pipeline testing.

The images mimic the appearance of medical/scientific imagery with narrow
intensity ranges, making histogram equalisation visually meaningful.
"""

import argparse
import math
import os
import random
from PIL import Image, ImageDraw, ImageFilter


def make_image(index: int, size: int = 512) -> Image.Image:
    rng = random.Random(index * 1337 + 42)

    # Low-contrast base: intensities intentionally clustered in [60, 160]
    base = rng.randint(60, 100)
    img = Image.new("L", (size, size), color=base)
    draw = ImageDraw.Draw(img)

    # Gradient background
    for y in range(size):
        v = int(base + (y / size) * rng.randint(10, 40))
        draw.line([(0, y), (size - 1, y)], fill=min(v, 160))

    # Circular blobs (simulate tissue regions)
    for _ in range(rng.randint(3, 8)):
        cx = rng.randint(size // 6, 5 * size // 6)
        cy = rng.randint(size // 6, 5 * size // 6)
        r = rng.randint(20, 80)
        fill = rng.randint(80, 155)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)

    # Fine texture via sine waves
    px = img.load()
    for x in range(size):
        for y in range(size):
            wave = int(8 * math.sin(0.05 * x) * math.cos(0.05 * y))
            px[x, y] = min(160, max(60, px[x, y] + wave))

    # Slight blur to smooth blocky edges
    img = img.filter(ImageFilter.GaussianBlur(radius=1))
    return img


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic low-contrast PGM images"
    )
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--outdir", default="data/input")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    print(f"Generating {args.count} images ({args.size}x{args.size}) -> {args.outdir}")

    for i in range(args.count):
        img = make_image(i, args.size)
        path = os.path.join(args.outdir, f"image_{i:04d}.pgm")
        img.save(path)
        if (i + 1) % 30 == 0 or i == args.count - 1:
            print(f"  {i + 1}/{args.count}")

    print("Done.")


if __name__ == "__main__":
    main()
