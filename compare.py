"""Measure how well each method rebuilds detail that was really there.

Each sharp picture is shrunk to a quarter of its size, upscaled again with every
method, and compared with the original. Run `python compare.py`.
"""

import argparse
import time

import cv2
import numpy as np
from PIL import Image
from skimage import data
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from enhance import METHODS, SCALE

# Sample pictures that come with scikit-image.
PICTURES = {"cat": data.chelsea, "astronaut": data.astronaut, "coffee": data.coffee}


def sharp_picture(name, size=None):
    """Return a picture in OpenCV's colour order, cropped to divide by 4."""
    picture = cv2.cvtColor(PICTURES[name](), cv2.COLOR_RGB2BGR)
    if size:
        top = (picture.shape[0] - size) // 2
        left = (picture.shape[1] - size) // 2
        picture = picture[top : top + size, left : left + size]
    height, width = (side - side % SCALE for side in picture.shape[:2])
    return picture[:height, :width]


def shrink(picture):
    """Shrink with Pillow's smooth bicubic filter, the usual way to test upscaling."""
    height, width = picture.shape[:2]
    small = Image.fromarray(picture).resize(
        (width // SCALE, height // SCALE), Image.Resampling.BICUBIC
    )
    return np.asarray(small)


def quality(original, rebuilt):
    """Return PSNR and SSIM. Higher means closer to the original."""
    if original.shape != rebuilt.shape:
        raise ValueError(f"Sizes differ: {original.shape} and {rebuilt.shape}")
    return (
        peak_signal_noise_ratio(original, rebuilt, data_range=255),
        structural_similarity(original, rebuilt, channel_axis=2, data_range=255),
    )


def compare(names, size=None):
    """Return {method: (PSNR, SSIM, seconds per picture)}, averaged."""
    results = {}
    for name in names:
        method = METHODS[name]()
        rows = []
        for picture in PICTURES:
            original = sharp_picture(picture, size)
            small = shrink(original)
            start = time.perf_counter()
            rebuilt = method(small)
            rows.append((*quality(original, rebuilt), time.perf_counter() - start))
        results[name] = tuple(np.mean(rows, axis=0))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--size", type=int, help="use only the middle of each picture")
    options = parser.parse_args()
    print(f"{'Method':10}{'PSNR':>8}{'SSIM':>8}{'Seconds':>9}")
    for name, (psnr, ssim, seconds) in compare(options.methods, options.size).items():
        print(f"{name:10}{psnr:>8.2f}{ssim:>8.3f}{seconds:>9.2f}")


if __name__ == "__main__":
    main()
