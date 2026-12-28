"""Checks for the mistakes the first version of this project made.

These tests need no downloads: they use the two methods without AI, and a
stand-in model that simply repeats each pixel.
"""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

import compare
import enhance


def make_clip(path, frames=5, size=(64, 48)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), 40 + i * 30, np.uint8))
    writer.release()


class EnhanceTests(unittest.TestCase):
    def test_video_keeps_every_frame_at_four_times_the_size(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder, "in.mp4"), Path(folder, "out.mp4")
            make_clip(source)
            self.assertEqual(enhance.enhance_video(source, target, enhance.bicubic()), 5)
            video = cv2.VideoCapture(str(target))
            count = 0
            while (result := video.read())[0]:
                self.assertEqual(result[1].shape, (192, 256, 3))
                count += 1
            video.release()
            self.assertEqual(count, 5)

    def test_missing_video_is_reported(self):
        with self.assertRaises(ValueError):
            enhance.enhance_video("missing.mp4", "out.mp4", enhance.bicubic())

    def test_bad_options_stop_before_any_download(self):
        with tempfile.TemporaryDirectory() as folder:
            clip, picture = Path(folder, "in.mp4"), Path(folder, "in.png")
            make_clip(clip)
            cv2.imwrite(str(picture), np.zeros((8, 8, 3), np.uint8))
            for arguments in (
                ["missing.mp4", "out.mp4"],
                [clip, clip],
                [clip, Path(folder, "out.mp4"), "--max-frames", "0"],
                [clip, Path(folder, "nowhere", "out.mp4")],
                [picture, Path(folder, "out.mp4")],
            ):
                command = ["enhance.py", *map(str, arguments)]
                with (
                    self.subTest(arguments),
                    patch.object(sys, "argv", command),
                    patch.object(enhance, "fetch") as fetch,
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    with self.assertRaises(SystemExit):
                        enhance.main()
                    fetch.assert_not_called()

    def test_model_output_keeps_brightness_colour_and_size(self):
        stand_in = torch.nn.Upsample(scale_factor=enhance.SCALE)
        method = enhance._torch_method(stand_in, "cpu", multiple=8)
        frame = np.zeros((30, 45, 3), np.uint8)
        frame[:] = (200, 120, 40)
        large = method(frame)
        self.assertEqual(large.shape, (120, 180, 3))
        self.assertTrue((large == (200, 120, 40)).all())


class CompareTests(unittest.TestCase):
    def test_a_blurred_copy_scores_lower_than_a_perfect_one(self):
        original = compare.sharp_picture("cat", 128)
        self.assertEqual(compare.quality(original, original)[1], 1.0)
        rebuilt = enhance.bicubic()(compare.shrink(original))
        self.assertLess(compare.quality(original, rebuilt)[1], 0.99)

    def test_different_sizes_are_refused(self):
        original = compare.sharp_picture("cat", 128)
        with self.assertRaises(ValueError):
            compare.quality(original, compare.shrink(original))


if __name__ == "__main__":
    unittest.main()
