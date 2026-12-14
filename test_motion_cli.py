"""End-to-end test: MP4 input -> CLI -> readable MP4 and motion CSV."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


class MotionCLITest(unittest.TestCase):
    def test_encoded_video_and_frame_report(self):
        width, height, fps, count = 320, 192, 20, 12
        engine = Path(__file__).with_name("motion_color.py").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.mp4"
            output = root / "overlay.mp4"
            report = root / "motion.csv"
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
            self.assertTrue(writer.isOpened(), "The MP4V fixture encoder did not open")
            texture = np.random.default_rng(2026).integers(
                20, 235, (height, width), dtype=np.uint8
            )
            texture = cv2.GaussianBlur(texture, (5, 5), 0)
            try:
                for i in range(count):
                    transform = np.float32([[1, 0, 3 * i], [0, 1, 0]])
                    frame = cv2.warpAffine(
                        texture, transform, (width, height), borderMode=cv2.BORDER_REFLECT
                    )
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
            finally:
                writer.release()

            command = [sys.executable, str(engine), str(source), str(output), str(report)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=45)
            self.assertEqual(result.returncode, 0, result.stderr)

            with report.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([int(row["frame"]) for row in rows], list(range(1, count)))
            for frame_number, row in enumerate(rows, start=1):
                self.assertAlmostEqual(float(row["nominal_seconds"]), frame_number / fps, places=3)
                self.assertEqual(row["status"], "motion")
                self.assertGreater(int(row["right"]), 25)
                self.assertGreater(
                    int(row["right"]), sum(int(row[d]) for d in ("up", "down", "left"))
                )
                self.assertAlmostEqual(float(row["median_dx_px"]), 3, delta=0.4)

            cap = cv2.VideoCapture(str(output))
            try:
                self.assertTrue(cap.isOpened(), "Cannot decode the generated MP4")
                decoded = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    self.assertEqual(frame.shape, (height, width, 3))
                    decoded += 1
                self.assertEqual(decoded, count)
            finally:
                cap.release()

            before = (output.read_bytes(), report.read_bytes())
            retry = subprocess.run(command, capture_output=True, text=True, timeout=45)
            self.assertEqual(retry.returncode, 2)
            self.assertIn("new output filenames", retry.stderr)
            self.assertEqual((output.read_bytes(), report.read_bytes()), before)

    def test_static_encoded_video_has_no_false_motion(self):
        width, height, fps, count = 320, 192, 20, 10
        engine = Path(__file__).with_name("motion_color.py").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output, report = (root / n for n in ("static.mp4", "overlay.mp4", "motion.csv"))
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
            self.assertTrue(writer.isOpened(), "The MP4V fixture encoder did not open")
            texture = np.random.default_rng(42).integers(20, 235, (height, width), dtype=np.uint8)
            frame = cv2.cvtColor(cv2.GaussianBlur(texture, (5, 5), 0), cv2.COLOR_GRAY2BGR)
            try:
                for _ in range(count):
                    writer.write(frame)
            finally:
                writer.release()

            result = subprocess.run(
                [sys.executable, str(engine), str(source), str(output), str(report)],
                capture_output=True, text=True, timeout=45,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            with report.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), count - 1)
            for row in rows:
                self.assertEqual(row["status"], "below_threshold")
                self.assertEqual([row[d] for d in ("up", "down", "right", "left")], ["0"] * 4)
                self.assertEqual([row["median_dx_px"], row["median_dy_px"]], ["", ""])
            cap = cv2.VideoCapture(str(output))
            try:
                self.assertTrue(cap.isOpened())
                decoded = 0
                while True:
                    ok, _ = cap.read()
                    if not ok:
                        break
                    decoded += 1
                self.assertEqual(decoded, count)
            finally:
                cap.release()
