#!/usr/bin/env python3
"""Summarise prepared 2048 x 2048 PNGs for comparison with docs/preprocessing_reference.md.

Usage: python scripts/check_prepared_images.py /path/to/processed_png [--limit 300]

For each image, pixels are divided by 65535 and an Otsu threshold is taken on
the full 65536-bin histogram. The script prints the median and the 5th to 95th
percentile, across images, of the statistics listed in the reference page.
"""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image


def otsu(values16):
    hist = np.bincount(values16.ravel(), minlength=65536).astype(np.float64)
    levels = np.arange(65536, dtype=np.float64)
    w0 = np.cumsum(hist)
    m0 = np.cumsum(hist * levels)
    w1 = hist.sum() - w0
    valid = (w0 > 0) & (w1 > 0)
    mean0 = np.where(valid, m0 / np.maximum(w0, 1), 0)
    mean1 = np.where(valid, (m0[-1] - m0) / np.maximum(w1, 1), 0)
    return int(np.argmax(np.where(valid, w0 * w1 * (mean0 - mean1) ** 2, -1)))


def statistics(path):
    with Image.open(path) as im:
        arr = np.asarray(im).astype(np.uint16)
    if arr.ndim != 2:
        raise ValueError(f"{path}: expected a single-channel image")
    unit = arr.astype(np.float32) / 65535.0
    threshold = otsu(arr)
    above = unit[arr > threshold]
    q05, q50, q95, q999 = np.quantile(above, [0.05, 0.5, 0.95, 0.999])
    return {
        "Otsu threshold": threshold / 65535.0,
        "Fraction of pixels above threshold": above.size / arr.size,
        "5% quantile above threshold": q05,
        "Median above threshold": q50,
        "95% quantile above threshold": q95,
        "99.9% quantile above threshold": q999,
        "Image maximum": float(unit.max()),
        "Fraction of pixels equal to zero": float((arr == 0).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory")
    parser.add_argument("--limit", type=int, default=300, help="images to sample (default 300)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    paths = sorted(Path(args.directory).rglob("*.png"))
    random.Random(args.seed).shuffle(paths)
    rows = [statistics(p) for p in paths[: args.limit]]
    if not rows:
        raise SystemExit("no PNG files found")
    print(f"{len(rows)} images")
    print(f"{'Statistic':<38}{'median':>8}{'5%':>8}{'95%':>8}")
    for name in rows[0]:
        values = np.array([r[name] for r in rows])
        p5, p50, p95 = np.quantile(values, [0.05, 0.5, 0.95])
        print(f"{name:<38}{p50:>8.3f}{p5:>8.3f}{p95:>8.3f}")


if __name__ == "__main__":
    main()
